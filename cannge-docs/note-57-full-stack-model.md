# note-57: 全链路模型——从 llama.cpp 应用层到 310P3 芯片（2026-12-08）

目的：把分散在 note-18（ES→GE→session）、note-56 §15（GE→Python→编译器→芯片）、
note-36/53/55（性能墙定位）里的分段知识串成**一张完整分层图**，回答"一个 decode
token 从应用层到芯片走了哪些层、每层干什么、每层的地板和旋钮是什么"。

来源标注：每节末括号内是该层结论的出处（笔记或代码路径）。本文是整合层，不复读细节。

## 0. 总览图

```
L0  应用层      llama-cli / llama-server
                 | llama_context：建 ggml_cgraph（每 decode token 一张图）
L1  ggml 调度器  ggml_backend_sched：按 supports_op 把图切成 per-backend 连续段
                 | split 边界 = 跨后端拷贝 + 全同步（GGML_SCHED_DEBUG 打 SPLIT）
L2  ggml-cannge  backend vtable：supports_op 五道门 / prepare_plan / graph_compute 七阶段
                 | plan-key（地址无关签名）→ plan cache（256，LRU 驱逐）
L3  ES 构图层   graph-build：每个 ggml op → es op → ge::Graph（GE IR）
                 | 输出端口注册（note-55 修复）；EMIT_VERSION 版本钉
L4  GE 编译层   GEInitialize → Session → CompileGraph（FE pass + 算子实现选择 + tiling）
                 | graph_key = cannge_v<EMIT>_<sig-hash>（磁盘缓存可 warm）
L5  TBE 编译扇出 FE 线程池 → 每算子 Python 子进程 → 生成 .cce → bisheng/ccec 编译
                 | 310P3 必走此路（arch20 无 AscendC 覆盖）；扇出无 env knob
L6  GE 运行时   DavinciModel::Run：整图加载后逐 kernel 下发到 stream
                 | （V1 静态执行器 / RT2 动态执行器）
L7  驱动/芯片   libdrv → /dev/davinci* → 310P3（虚拟化 310Pvir04_3c，22139MB HBM）
                 | AICore M-200（dav-m200）= CubeCore + VectorCore
```

对照路径（同一框架内）：原生 CANN 后端 `GGML_CANN` = aclnn eager / aclrt 图化捕获，
到 L7 为止同路，但**不过 L4/L5/L6 的 GE 整图路径**：编译走 op_compile_processor
逐算子串行（有界内存），运行时走捕获图整段重放（无逐 kernel 下发地板）。

## 1. L0 应用层 → L1 调度器：切图逻辑

- llama.cpp 每个 decode step 构建一张 ggml_cgraph（RMS_NORM → MUL_MAT qkv →
  ROPE → 注意力（softmax）→ MUL_MAT wo → 残差 → FFN GLU → MUL_MAT lm_head）。
- ggml 调度器按 `supports_op` 把图切成连续段，每段给 CPU 或 CANNGE；
  段边界 = H2D/D2H 拷贝 + 调度器全同步（每边界流水线排干一次）。
- **门的形态决定碎片度**（note-56 §14.1）：mul_mat 批维门原来要求精确相等，
  GQA 的 q/kv 头比 2:1 广播被拒 → 每层 4 边界 → 0.6B 模型碎成 114/116 splits。
  放宽为"可整除"后 pp 114→58→2、tg 116→4。
- 原生 CANN 后端无此问题：全算子在设备，无边界（72 t/s 基线的结构性来源之一）。
  （note-27、note-36 §根因 1、note-56 §14）

## 2. L2 ggml-cannge 后端：七阶段与 plan 缓存

`ggml_backend_cannge_graph_compute`（graph.cpp）每 token 走七阶段：

```
sig/lookup → analyze（plan.cpp IO 分析） → bind_in（staging H2D, arena 打包）
→ bind_out（输出端口） → index snapshot（mask/索引 D2H） → GE exec → post（输出完成）
```

- supports_op 五道门：GRAPH 开关 → 叶子/元数据 → 禁用 env → 别名限制 →
  具名谓词（dtype/形状/参数）（ggml-cannge/README.md §Support decisions）。
- plan-key 地址无关（op/flags/形状/步长/op_params/端口/options），同形状层共享
  plan，去重正确（note-56 §13.2 复核）。
- 驱逐 256 上限；staging 属 plan 所有；staging 是设备内存不占宿主 RSS。
  （ggml-cannge/README.md、note-53、note-56 §13.2）

## 3. L3 ES 构图层：ggml op → GE IR

- 发射模块按 op 分文件：elementwise / norm / mul-mat / mul-mat-ge（受检 MatMulV2）
  / fattn / rope / tensor（view/cpy/set_rows）/ graph-build{,-io,-view}。
- 关键发射策略（都是踩坑产物）：混合 dtype 先 cast 到提升 dtype 再算再 cast 回
  （note-56 §10，强制与 ggml-cpu 同语义）；gemv 走 BatchMatMulV3（MatMulV3 无
  infer_datatype 注册会编译失败）；GQA 用 G-major BroadcastTo 扩头；
  GLU_QUICK 元语化（FastGelu 定义不符）；set_rows 图内 TSU 散射需注册输出端口
  （note-55 §1）。
- EMIT_VERSION 每改发射语义必 bump（磁盘缓存键防旧图静默复用）。

## 4. L4 GE 编译层：FE pass 与算子实现选择

- GEInitialize 依赖 TBE Python 栈（缺 numpy → InitCannKB 失败 → 全链路初始化
  失败，note-56 §6）；ACL 层不受 GE 初始化失败影响。
- CompileGraph：FE 融合 pass（fixpoint ≤3 次，note-26 A）→ 算子实现选择 →
  tiling → 产物 DavinciModel。
- 算子实现三分：unified_bank 静态内核（免编译，覆盖范围待核实）/ TBE Python
  dynamic .py（**310P3 唯一现实路径**：arch20 几乎无 AscendC 覆盖）/ AscendC
  .cpp（arch35）。`Ascend310P3.ini`：AIC_version=AIC-M-200、
  CCEC_AIC_version=dav-m200、Arch_type=1、NpuArch=2002。
- 磁盘缓存 `ge.graph_compiler_cache_dir`（默认 ~/.cache/cannge/ge）：
  冷 22.7s → 热 7.5s（21 图全命中 + 首图运行时初始化 ~6.5s）（note-55 §2）。
  （note-56 §15.1/15.3、note-26）

## 5. L5 TBE 编译扇出：内存大头所在

```
FE 编译线程池（graph_manager.cc:1179 thread_num=16 硬编码
 + op_impl_type_judge.cc:66 thread_num=8 硬编码，均无 env 覆盖）
  └ 逐算子 pywrapper → PyObject_CallObject(compile_op)
     → 每算子一个 Python 编译子进程（加载 numpy/tvm，RSS 135-550MB）
     → route.py forkserver server（daemon=False，跨编译累积不回收）
       + task_distribute worker × N（CANN_KNOWLEDGE_BANK_PROCESS_NUM 默认 8）
     → 生成 .cce（CCE C 源）→ bisheng/ccec（= clang 15.0.5）
       --cce-aicore-arch=dav-m200 -D__DAV_C310__ → te_<op>_<hash>.o
```

- 实测：1129 节点模型图 → ~169-194 个 python 编译子进程，RSS 聚合 ~23-26GB
  （峰值），去重 PSS ~4.65GB。**8GB cgroup 环境不可行**（note-56 §14.3）；
  此为当前 310P3 全 offload 的硬阻塞。
- knob 全无效清单：TILINGKEY_PARALLEL_JOB / ASCENDC_PAR_COMPILE_JOB /
  CANN_KNOWLEDGE_BANK_PROCESS_NUM / MAX_COMPILE_CORE_NUMBER / taskset——
  扇出源在 FE C++ 线程池，无 env 覆盖（note-56 §14.3）。
- **澄清**：编译器只有一个家族（bisheng = ccec，clang 15.0.5）；Python TBE/TVM
  是源码生成器不是编译器。aclnn 在 310P3 的 TBE 算子同样过 Python（更正
  note-55"aclnn 绕 Python"的过度断言）；aclnn 优势 = 编译逐算子串行（内存有界）
  + 静态内核免编译（note-56 §15.2/15.4）。

## 6. L6 GE 运行时：逐 kernel 下发（性能主墙）

- 加载后 `ge::DavinciModel::Run` 逐 kernel 下发（910B gdb 抽样坐实，note-55 §9）。
- 量化地板（910B + CANN 9.1.0）：GE 逐 op 下发 ~48µs vs aclnn eager ~10µs；
  kernel 实际工作 15-22ms/token，下发开销 ≈ 3-4x；整图 6575 op 时时间线被
  kernel 间等待占满。GE 融合确实工作（RmsNorm 五件成串），但
  broadcast-Mul+ReduceSum 不是可融合模式。
- **结构结论**：合并路径天花板 ≈ 20 t/s 量级；要到 71.7 需每 token kernel 数
  降到几百级 = 注意力收敛到单算子（IFA/PFA），而本 toolkit GE IFA 在 kv>8
  窗口即错（疑似平台缺陷，note-55 §10）。此结论为 910B 口径，**310P3 尚无
  运行时性能数据**。
- 注意：IF 310P3 编译侧内存问题解决（更大 cgroup），运行时逐 kernel 下发
  地板在 310P3 的表现未测——不能从 910B 外推。
  （note-53 批 Y/Z、note-55 §3/§9、note-54 结构墙）

## 7. L7 驱动与芯片

- 虚拟化环境：`310Pvir04_3c`、/dev/davinci197、vfid=2、22139MB HBM；
  driver 25.5.0；CANN 9.1.0（timestamp 20260730）。aarch64 96 核主机，
  但 cgroup v1 8GB 内存上限（OOM 实证）。
- 芯片：310P3 = arch20，AICore M-200（dav-m200）+ VectorCore + CubeCore；
  kernel .o 目标架构 dav-m200，定义宏 __DAV_C310__。
- 虚拟化旁证噪音（非致命）：drvGetMasterDeviceInTheSameOS ioctl 失败、
  halGetSocVersion ret=0xfffe（随后回退识别成功）——判别真问题时先排噪。
  （note-56 §2/§6/§15.3）

## 8. 单 token 数据流（合并路径，CONT_NC 合并且已通过验证的配置）

```
CPU: embedding GET_ROWS → H2D
CANNGE 整图（~7300 op）：RMS → BMM(gemv) → rope → 注意力 → FFN → 末行 slice
CPU: D2H logits 0.6MB → softmax/argmax → 下一 token
```

- 每 token 仅 3 个调度边界；稳态 18.0 t/s（910B，note-36 口径，-n 64
  --ignore-eos）；分裂路径 6.3 t/s（长上下文下 CPU 岛随窗口变贵）。
- NGL=1 部分 offload 在 310P3 冒烟通过（对拍 NMSE ~2-8e-14，note-56 §13.1）；
  全 offload 被 §5 的编译内存阻塞。

## 9. 旋钮速查（按层归属）

| 层 | 旋钮 | 作用 |
|---|---|---|
| L1 | NGL / -ngl | offload 层数（harness MODEL_CHECK_NGL 部分 offload 复跑） |
| L2 | GGML_CANNGE_GRAPH | 图路径总开关 |
| L2 | GGML_CANNGE_GQA=kq/v/all | GQA 分裂图模式 |
| L2 | GGML_CANNGE_SCATTER | 图内 TSU set_rows 散射（修复后正确） |
| L2 | GGML_CANNGE_CONT_NC | 非连续 CONT 合并且（合并路径前提） |
| L3 | GGML_CANNGE_BMM_GEMV | M=1 走 BatchMatMulV3 gemv |
| L3 | EMIT_VERSION（源码内） | 发射语义版本，改必 bump |
| L4 | GGML_CANNGE_GE_CACHE_DIR | GE 编译磁盘缓存目录，置空关闭 |
| L3/L2 | GGML_CANNGE_FA / DISABLE_* / NO_RMS | FA opt-in / 算子禁用排障 |
| 观测 | DEBUG_TIMING / DEBUG_IO / DEBUG_COMPILE / DEBUG_SIG / GGML_SCHED_DEBUG | 七阶段计时 / 校验和 / 编译时间戳 / 签名 / SPLIT 结构 |

## 10. 本模型的已知空白（诚实清单）

1. GE 运行时（L6）内部 task 队列/下发机制的源码级细节未深挖（runtime/v1
   task sink 目录存在，未读）——"逐 kernel 下发 ~48µs"是实测地板，机制解释
   仍停留在观测层。
2. 310P3 的 GE 运行时性能未测（编译阻塞先行）；910B 的 20 t/s 天花板结论
   能否外推 310P3 未知。
3. unified_bank 静态内核在 310P3 的实际覆盖范围未核实（免编译潜力）。
4. aclnn 静态内核免编译的覆盖清单未做。
5. IFA kv>8 失败的根因（平台缺陷 vs 参数语义）未结——note-55 §10 建议的
   block_table/paged 语义深挖未执行。

## 11. 补记：910B3 / 310P3 的 AscendC vs TBE 路线差异（2026-12-08）

两 SoC 在 L4/L5 的实现路线**结构性不同**，由 arch 代际决定：

| | 310P3 | 910B3 |
|---|---|---|
| arch | arch20（AIC-M-200 / dav-m200） | 有 AscendC 覆盖的更新代际（bmm_v3 的 ascendc 仅在 arch35 存在，note-56 §15.3） |
| TBE ops-info 注册 | 最全：872 条，含 legacy 794（note-19 §2） | 仅 cv+math+nn+oam 264 条，**无 legacy**；Add/Sub/Mul/Div/Square/ReduceMean/Rsqrt/Slice/Concat 等普通算子**零条目** |
| 普通算子实际实现 | TBE Python dynamic .py（唯一路径） | **非 TBE-python 通道**（note-19 §4.2 明言），AscendC 直编是最合理解释——C++ impl 直接喂 bisheng，无 Python codegen |
| matmul dtype 注册 | 仅 f16 → F32 只能精度回退（rel~1.5e-3） | f16+f32+bf16 → 真 FP32 直算（rel 3.7e-7），有 bf16 潜力（note-19 §4.1/§6） |
| 编译侧内存 | FE fanout ~169 Python 进程，RSS 23-26GB——8GB cgroup 死结 | AscendC 无 forkserver 扇出，编译内存有界（910B 各轮从未记录编译 OOM） |
| 运行时 | 与 910B 相同：.o kernel 由 DavinciModel 逐 kernel 下发 | 结构墙与实现语言无关（note-53/55） |

推论：
1. **310P3 的 8GB cgroup 死结是 arch20-TBE-only 的结构性后果**，不是缺 knob——出
   路只有大内存环境 / unified_bank 免编译（310P 覆盖未核实）/ 换机 / aclnn 生产化。
2. **910B 的性能结论（20 t/s 天花板、逐 kernel 下发墙）编译侧机制与 310P3 不同**，
   外推需谨慎；反过来 310P3 运行时墙可能比 910B 更重（Python 生成的 TBE kernel
   粒度假设未验证）或更轻，未测不得断言。
3. 待核实（升格自 §10）：910B 的 arch 归属与 ascendc 目录实测覆盖清单；GE 实现
   选择优先级源码行（op_impl_type_judge 按算子在 ascendc/tbe/aicpu/static 间的
   选择逻辑）；910B 普通算子"非 TBE-python 通道"钉死为 AscendC（当前是强推断，
   非直接证据）。

## 12. 补记 2：CANN 全链路开源仓盘点 + aclnnQuantMatmulV4 钉死（2026-12-08）

### 12.1 GitCode cann 组织仓清单（逐仓 HTTP 探测确认，2026-12-08）

| 层 | 仓 | 状态 |
|---|---|---|
| 图引擎 | `cann/ge` | 开源（本地已有 v9.1.0 检出） |
| 图元数据 | `cann/metadef` | 开源 |
| aclnn 框架 | `cann/opbase` | 开源 |
| 算子库 | `cann/ops-nn` / `ops-math` / `ops-cv` / `ops-transformer` | 开源 |
| 算子库（legacy） | `cann/ops-legacy` | 403 受限（TBE Python legacy 实现疑在此，未取证） |
| 运行时+维测 | `cann/runtime` | 开源（2025/12 首次上线；含 msprof/adump/log；2026/4 起支持 950） |
| 驱动 | `cann/driver` | 开源 |
| 自动融合 | `cann/graph-autofusion` | 开源（SuperKernel + Autofuse——note-55 §7 提到的超核路线有源码了） |
| 通信 | `cann/hccl` | 开源 |
| 算子模板 | `cann/catlass`（matmul 模板）/ `cann/pypto` | 开源 |
| 版本说明 | `cann/release-management` | 开源 |
| 毕昇编译器 | `bisheng-community` org 存在但仓名未取到（JS 渲染 + API 限流） | 待查 |
| ACL 本体/ATC 打包 | 未找到独立仓（ACL 接口疑在 runtime/opbase 内） | 待查 |

组织边界（2026-12-08 探测）：GitCode 上 `cann` 与 `Ascend` 是两个分工不同的组织——
`cann` = CANN 核心软件栈（ge/ops/runtime/driver，2025/12 起逐层开源）；
`Ascend` = 昇腾生态层（ModelZoo-PyTorch、MindSpeed-LLM、MindIE-SD、modelzoo、
pytorch 适配、msit/tools）；`ascend` 小写是重定向层（ascend/pytorch → 301）。
另：atomgit.com/cann 有同内容镜像（modelzoo/runtime/AscendCL）。

方法备注：gitcode API 匿名配额耗尽（429），仓单靠 URL 探测（200/403/404）+
`git clone --depth 1 --filter=blob:none --no-checkout` 树克隆取证，无下载流量压力。

### 12.2 aclnnQuantMatmulV4 三问钉死（ops-nn 树克隆取证）

1. **它是谁的 API**：aclnnQuantMatmulV4/V5 是同一 GE 算子 `QuantBatchMatmulV4`
   的两代 aclnn API（`op_host/op_api/acclnn_quant_matmul_v5.cpp` 所在目录即
   quant_batch_matmul_v4；8.5.0 公告 V1~V4 废弃、统一迁 V5 与此吻合）。
   属于 **aclnn API 层（note-57 对照路径的 L4'）**，既不是 AscendC 也不是 TBE。
2. **调用后走哪条路**：该算子实现 = `op_kernel/quant_batch_matmul_v4.cpp`
   （AscendC common + arch31/arch35 变体）+ `op_host`（tiling/config/op_api）+
   `op_graph`（含 QuantBatchMatmulV4ToV3FusionPass 图融合回退）。**纯 AscendC，
   无 TBE Python** → 首次调用 bisheng 直编 .cpp→.o（缓存后免编译），不触发
   Python 扇出。
3. **310P3 不支持 V4/V5**：`op_host/config/` 有 ascend910b/910_93/950/960dt/960pr/
   350/kirin 配置，**无 ascend310p**。310P3 的量化正路是 QuantBatchMatmulV3。

### 12.3 对 note-56 §15.3 的修正（重要）

"310P3=arch20 几乎无 AscendC 覆盖"**部分成立需分算子**：
- `batch_mat_mul_v3`（CANNGE gemv 在用的）：op_kernel 仅 arch35——310P3/910B
  只能走 TBE（note-56 原结论对此算子成立）；
- `quant_batch_matmul_v3`：**有 arch20 AscendC 变体**——量化 V3 在 310P3 可走
  AscendC（master 源码层；9.1.0 toolkit 磁盘是否已带待上机核，但其
  config/ascend310p/ 同时有 runtime_kb.json 与 `_binary.json`，预编译内核线索）。
- `addmv`/`einsum` 等无 op_kernel 目录：内核不在 ops-nn（预编译 binary 托管，
  config 有 _binary.json 注册）——"无源码≠走 Python"。
- ops-nn 全仓零 `/tbe/` 目录：TBE Python 实现不在算子仓体系内（legacy 疑在
  受限的 ops-legacy 仓或闭源 opp 包）。

### 12.4 项目含义

1. CANNGE 的 GE 图路径若未来接量化 mul-mat：**310P3 侧应评估 GE 的
   QuantBatchMatmulV3（有 arch20 AscendC/预编译线索），而非 aclnn V5**；
   910B/910C/950 才在 V5 支持面内。
2. note-55 §7 的"超核/super_kernel"路线现在有源码：`cann/graph-autofusion`。
3. 310P3 编译内存死结的一个新出口被证实存在：量化热点算子有预编译
   binary（_binary.json）时免编译——但前提是算子在免编译清单内，覆盖面待核。

## 13. 术语辨析汇编（2026-12-08 概念问答固化）

### 13.1 编译计数：2 次真编译 + 2 道伪编译

全链严格意义的"编译"只有 2 次；另有 2 道常被叫"编译"实为其他：

| 命名 | 是什么 | 输入 | 输出 | 何时 |
|---|---|---|---|---|
| Host 程序编译（g++，真） | llama.cpp/ggml/ggml-cannge + 链 CANN host 库 | C++17 源码 | host ELF .so/.out | 构建时，一次 |
| Kernel 编译（bisheng/ccec，真） | 单算子 AICore kernel | `.cpp`(AscendC) 或 `.cce`(TBE 生成) | `te_<op>_<hash>.o`（AICore 机器码，非 host ELF） | JIT 首调每算子；AOT/缓存命中为 0 次 |
| TBE 源码生成（伪） | Python 打印 C 源码 | .py DSL 模板 | .cce 文本 | JIT 首调，仅 TBE 路线 |
| GE 图编译（伪） | 图变换/装配规划 | ge::Graph（ES 构图的内存 IR） | DavinciModel（.o 引用+tiling 参数+调度序） | 冷编译/磁盘缓存命中则跳过 |

课本对照：kernel 编译 = `.c->.o` 段（bisheng 内部合并了 `.s`）；**device 侧无 `.out` 环节**
——ld 链接被 firmware 动态装载 + 运行时定址取代。AOT（`_binary.json`）则两次编译
出厂前已跑完，运行时 0 次。

### 13.2 每步在优化什么 / 能缓存什么

| 步骤 | 优化对象 | 缓存（键 → 位置） |
|---|---|---|
| Host 编译 | host 侧 CPU 代码，与 NPU 无关 | 无（构建侧 ccache 除外） |
| TBE 源码生成 | 不优化性能，只把 tiling 结果嵌进 DSL 模板 | 不单独缓存，并入 kernel 缓存 |
| Kernel 编译（bisheng） | AICore 机器码质量：指令调度/软件流水/双缓冲/寄存器分配（dav-m200 特性） | op kernel 缓存：算子+arch+shape+tiling；AOT `_binary.json` |
| Tiling 计算 | 数据切分方案：切块尺寸/循环序/双缓冲（决定访存效率，device 侧最重要决策） | 静态 shape→固化进 DavinciModel（随 GE 磁盘缓存）；JIT 动态 shape→按形状缓存；真动态→每次现算，永不缓存 |
| GE 图编译 | 图级：Z-Fusion 融合、常量折叠、消 transdata、显存复用规划、调度序/stream | plan cache（进程内 256 LRU，键=图结构+shape）+ GE 磁盘缓存（键=graph_key=`cannge_v<EMIT>_<sig>`） |
| 装载执行 | 无优化；kernel 驻留 device 至 model 卸载（会话级复用） | 无新缓存 |

规律：越靠上层缓存粒度越大、只做结构优化；越靠下层产物越近机器码、命中条件越苛刻
（arch/shape/tiling 全对齐）。改一次 emit 逻辑 graph_key 全变 → 两层缓存同时失效。

### 13.3 Tiling 与三种 shape 态

Tiling = 定三件事的一组**参数**（不是代码）：切块尺寸（塞进 UB/L0A/L0B，片上只有
几十~几百 KB）、循环扫描序（访存局部性）、双缓冲策略。kernel 编译优化"怎么算"，
tiling 决定"搬什么、按什么顺序搬"。三态区别在于"执行前 M 是否已知 / 同样的形状
还会不会再出现"：

| | 静态 shape | JIT 动态 shape | 真动态 shape |
|---|---|---|---|
| shape 何时知 | 建图时写死 | 运行前知，取值集小且重复 | 运行时才知，取值几乎不重复 |
| kernel | 按定死形状编一份 .o | 每种见过的形状编一份 | 编一份符号维 .o，形状作运行时参数 |
| tiling | 编译期算一次 | 每新形状首次算一次 | 每次运行 host tiling 函数现算 |
| 缓存 | 随 GE 磁盘缓存永久命中 | 按形状键缓存 | 键空间无界，永不缓存 |
| 典型 | 固定 batch 服务 | llama.cpp decode(M=1)/prefill 双形态 | 任意长度流式输入 |

### 13.4 为什么 GE 图编译"不是编译"却能定 tiling

编译=翻译（源码→机器码，bisheng 的活）；优化=决策（选参数/融合/内存规划，不需要
翻译）。GE 握着 tiling 决策必需的两样：每个 tensor 的精确 shape + 全局上下文
（融合边界、显存预算、调度序），调用各算子 host `.so` 里注册的 tiling 函数，把结果
连同融合方案写进 DavinciModel。DaviniModel 里一个比特机器码都没有（故非"真编译"），
但 fused kernel 的 tiling 只能在这层定（融合发生在这层）。比喻：bisheng=印刷厂，
GE=主编——主编不印一个字，但书好不好读是主编定的。

### 13.5 解释 / 编译 / JIT 光谱与税模型

| | 翻译税交给谁 | 交税频率 |
|---|---|---|
| 解释执行 | 每条语句 | 每次执行都交 |
| 无缓存 JIT | 每个编译单元 | 每次进程运行交一次 |
| 全缓存 JIT | 每个编译单元 | 只在历史上第一次交 |
| AOT | 每个编译单元 | 构建时交，运行永不交 |

JIT 夹在解释与编译中间：首次执行时编译，产物存 JIT 缓存，之后跑原生码。JIT 缓存=
编译产物记忆库（键=待编译单元，值=机器码）——成立的前提是 JIT 产物与 AOT 产物
**格式相同**（我们的 op kernel 缓存与 GE 磁盘缓存即其两实例；`_binary.json`=出厂替
你把 JIT 跑完）。注意粒度修正：无缓存 JIT 与解释的等价只在"每次运行"维度成立；
进程内 JIT 过的单元仍是原生码（解释器永远到不了）。Ascend 光谱无"解释"端——无人
逐行解释 .cce，一切编译成 .o 才上核；TBE 跑 Python 是代码生成不是解释执行。

### 13.6 om、graph_key 与 JIT/AOT 双维度

`.om` = DavinciModel 的磁盘序列化（含权重烘焙），位于 GE 图编译与 runtime 装载之间，
是"同一层的东西，内存态 vs 磁盘态"。ATC 只是 GE 的离线打包壳（compile+序列化）；
CANNGE 走 runtime session ESTABLISH——同一个 GE、同一趟编译，产物留内存不落成 om。
我们的 GE 磁盘缓存功能上是"匿名 om"：隐式、不含权重（权重永远在 ggml/GGUF 手里）、
按图签名组织——正好绕开 om 三摩擦（静态 shape 烘焙 / 权重所有权 / 死图）。

JIT/AOT 是两个独立维度（图级 × kernel 级）：ATC=图 AOT+kernel AOT；CANNGE 冷启动
=双 JIT；两级磁盘缓存热启动后表现=AOT。om 文件本身不分 JIT/AOT（中性容器，不记
生产方式）；生产方式内部可混合（ATC 遇未预编译 shape 当场 JIT 补编）。

### 13.7 ES / GE / aclnn 三层关系

ES=建图接口/格式（ge::Graph 数据结构，头文件库 `include/es/es_*.h`）；GE=吃图纸的
引擎（编译+运行时）。aclnn=把"构图"代劳了的同级前端：每个 API 调用内部建一张
**单节点 GE 图**（op_api 实现可见），对用户零构图负担但每次调用有固定 host 税，
且永远丧失跨 op 融合。调用全景：`aclnn / ES 图 → GE(host 编译/调度) → kernel(.o)
→ AICore`。"只用 GE 不用 ES"可行：裸 GE API（op::Data + graph->AddOp）是底层直控
接口，JittorInfer master 即全程使用，executor/session 流程与 ES 版完全一致
（note-1 §1）；ES 只是链式 builder 糖衣，自定义算子处 ES 版也回退裸 GE。
元语分解=有尊严的丐版：语义由文档化 IR 原语自证（T1-T3），性能靠 GE 自动融合捞回；
fallback 阶梯性能递增/可维护性递减：元语分解 → 复合算子（aclnn/ES 单节点）→
自定义 AscendC op。

### 13.8 DSL / TBE / AscendC / bisheng / TVM

- bisheng = ccec（同一 clang 15.0.5）；目标架构：310P3=dav-m200，910B=dav-c220。
- DSL=嵌在 Python 里的算子级领域语言（TBE 即此类；TVM 的 TE 是同一范式的祖师爷：
  Python 高层描述 → 生成 CUDA C/LLVM IR → 编译）。工序两段：Python **打印** `.cce`
  源码（代码生成）→ bisheng 编译 `.cce`→`.o`（真编译）。
- AscendC 弃 DSL 不是"更深的底层"，是**同层不同源**：DSL 与 AscendC 源码都喂同一个
  bisheng；差别在源码谁写、抽象多厚。砍掉的只是"代码生成器"这个中间商——DSL 的
  下限是它的上限，AscendC 的上限是作者的硬件功底。代价：JIT 起 Python 进程的
  税、运行时 Python 环境依赖；收益：单次编译轻、无 lowering 天花板。

### 13.9 C++ 模板元编程类比（理解助手）

静态 shape=模板特化 `matmul<1,4096>`；JIT 动态 shape=带记忆化的实例化
（map<ShapeKey, Kernel>，首见实例化、之后查表）；真动态=类型擦除/运行时传参
（一份代码形状无关，动态 tiling 函数=半编译半运行的混合体，C++ 无完全对应物）。
tiling 函数=constexpr 计算；AOT `_binary.json`=常用实例化提前烘进发布库。类比失效
三处：Ascend 的"编译期"被劈成 GE 决策与 bisheng 翻译两道工序两个缓存；实例化表
跨进程持久化（磁盘缓存五层）；真动态的 tiling 决策推迟到运行时但由预编译小函数执行。

### 13.10 AICore 为何不能整图一个 kernel

三个硬约束：①AICore 上无 OS/虚拟内存/堆栈分配/libc，kernel 由 firmware 整块装入
有限指令内存，片上 buffer 编译期定死；②SPMD 数据并行语义，模型控制流属 host；
③权重是数据不是代码，躺 DDR。"整模型作为一个程序"的需求已由 DavinciModel+host
runtime 满足——device 侧被刻意保持为纯计算插件。与 CUDA 同构（也不会把整个网络
写成一个 kernel）。GE 融合是把"合法范围内的 kernel 变大"，单位是融合子图不是单算子。

## 14. 决策记录：310P3 TBE 编译 OOM 的完整因果链与应对路线（2026-12-08）

### 14.1 问题与证据链

问题：note-56 §13.3 定性的"tg 编译阶段 cgroup OOM"此前缺"为什么非要编译"这一环。
本节补齐。证据全部取自 ops-nn 树克隆（master @8983aa8）+ 本仓 note。

1. **gemv 算子在 310P3 是 TBE-only**：`batch_mat_mul_v3/op_kernel/` 仅 arch35 有
   AscendC 源码，无 ascend310p 源码目录（note-57 §12.3 同结论）。
2. **但它的 AOT 清单存在且很薄**：`op_host/config/ascend310p/batch_mat_mul_v3_binary.json`
   仅 3 条，全部要求 dtype=FP16 且 **adj_x2=false**（三条分别为 x1 ND/NZ、x2 NZ、
   输出 ND/NZ 的 format 组合）；shape 维度为 `[-2]` 全动态——**键里无 shape，
   限制全在 dtype/format/adj 三元组**（导出件：`work/bmmv3-310p-binary.json`）。
3. **我们的映射恰好全 miss**：note-14 映射 `BatchMatMulV3(es1, es0, nullptr, nullptr,
   false, true)` 的 adj_x2=true 与三条全不符 → GE 走 JIT TBE → Python 扇出
   → note-56 §13.3 的 ~12 worker/split、RSS 0.4-1.1GB → 8GB cgroup OOM。
4. **GE 不会替我们归一化**：`batch_matmul_transpose_fusion_pass.cpp` 的方向确为
   "吸收 Transpose→翻转 adj"，但其算子名单仅 MatMul/MatMulV2/BatchMatMul/
   BatchMatMulV2（bmm-tp-fusion.cpp:82-83），**不含 BatchMatMulV3**，对我们无效
   （导出件：`work/bmm-tp-fusion.cpp`）。
5. **TBE AOT 是普遍机制**：全树 1991 个 `_binary.json`，按芯片归档——AOT 路线无关，
   TBE/AscendC kernel 出厂都预编译（§12.3"无源码≠走 Python"同机制）。

### 14.2 决策

- **D1 不追 AOT 键**：不改映射去凑 `adj_x2=false` 等内部键。理由：①键语义未文档化
  （T5 级内部细节，违反 note-11 证据纪律）；②畸形构图自锁 GE 优化空间；③版本
  维护性无锚。若华为未来把 adj_x2=true 加进 AOT 覆盖，现状自动白捡命中。
- **D2 编译时预热**：面向源码编译发行模式（用户本机编译/运行/同版本 CANN），
  预热做成 CMake target，构建期焐热 kernel 缓存——移植性与版本耦合问题天然消解。
  抬 cgroup/加内存方案否决（用户机器不可控）。
- **D3 动态保底 + 静态增值**：两层 kernel 共存不冲突——通用兜底（AOT/动态 binary，
  键无 shape）与形状特化（JIT per-shape .o，键有 shape）匹配精度不同、可同存。
  路线：**动态 shape 图作为保底层**（kernel 与形状解耦 → 构建期按 dtype 枚举预热
  完备，运行时任意形状零编译），热点静态形状的特化 kernel 随运行自然 JIT 长出、
  落同一磁盘缓存作增值层。静态图模式下构建期预热不可行（构建时不知用户模型
  hidden 维/n_ctx），此为本路线的架构前提。

### 14.3 待验证清单

| # | 问题 | 决定性 |
|---|---|---|
| V1 | FE/TBE 编译是否无需插卡（纯 toolkit 编 dav-m200 目标） | 决定无卡构建机可否预热 |
| V2 | 动态图编译一次后，运行时全新 shape 是否真零编译零 Python（仅 host tiling 现算） | 决定 D3 保底层效力 |
| V3 | GE 两层 kernel 并存时的选择优先级（特化 .o vs 动态 binary）；仅动态 binary 时静态图是否真免编译 | 决定增值层与保底层的交互 |
| V4 | 动态 shape 建图的代价实测：相对静态图失去的形状特化性能差多少 | 决定 D3 是否需混合建图 |

### 14.4 证据文件索引（本工作区）

- `work/bmmv3-310p-binary.json`：310P3 bmm_v3 AOT 清单原文（3 条，全 adj_x2=false）
- `work/bmm-tp-fusion.cpp`：transpose 融合 pass 全文（名单不含 V3）
- `work/bmm-graph-infer.cpp`：bmm_v3 graph_infer（dtype 约束：fp16/fp32/bf16，16 进 32 出合法）
- 扇出/OOM 数据：note-56 §13.3；映射出处：note-14 §5
