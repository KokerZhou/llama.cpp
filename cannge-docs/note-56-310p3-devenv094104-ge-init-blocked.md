# note-56: 310P3 新环境（DevEnv_094104）接手核对——GE 依赖补救、elementwise dtype 修复与最小对拍（2026-12-05）

本轮在 310P3 新环境 DevEnv_094104 上接手 CANNGE 工作：交接阅读、核对现有构建，
并按 `ggml/src/ggml-cannge/tests/HARDWARE.md` 做最小正确性验证。后端可枚举、
现有 Release 构建产物核对无误。首次图执行失败：GEInitialize 在 TBE Python 栈
因缺 numpy 无法初始化（笔记已记载的坑，见 §6 更正）。经用户授权按 note-8 §3
补救后 GE 初始化打通；最小对拍锁定两类 E13025 失败（dtype 提升未插 Cast），
随后按用户指示完成 elementwise dtype 修复并复验全绿（§10）：ADD/SCALE/SILU
96 OK / 133 NS / 0 FAIL，SUB/MUL/DIV 209 OK / 237 NS / 0 FAIL。

## 1. 交接阅读范围

- 笔记树无 AGENTS.md。已读 HANDOFF.md、cannge-docs/README.md、note-11（文档来源
  分级）、note-13（代码风格）、note-16（验证规范）、note-17（兼容性版本）。
  本轮不涉及回退，note-15 顶部用户定稿未展开。
- **遗漏与补读**：阻塞定位后补读 note-8 §3 与坑表、note-12 §2.2、note-18 §2.2，
  确认 GEInitialize 缺 python 依赖失败是已记载坑（详见 §6 更正），交接阅读最初
  未覆盖这三篇环境篇，教训是阻塞排查前先查坑表。
- 代码树：仓库根 AGENTS.md、ggml/src/ggml-cannge/AGENTS.md、tests/HARDWARE.md、
  tests/310P3-RESULTS.md。关键点：数值测试必须 LD_PRELOAD 本目录独立构建的
  `libcannge-status-guard.so`（失败即 exit 90 并打印后端与图节点），加外部
  timeout；`-b` 精确匹配后端名；日志放 checkout 外。

## 2. 环境基线（本机实测）

- 代码 HEAD：`73865fc205dfe4109f807f4f1077ae19a0bcf772`（cannge 分支，工作树
  干净，与 origin/cannge 一致）。笔记分支 HEAD（本轮开始时）：`4fcf37f`。
- SoC：Ascend310P3（CANN 运行时报告），npu-smi 显示虚拟设备 `310Pvir04_3c`，
  设备显存 22139MB（Bus-Id 0000:82:00.0，/dev/davinci197，vfid=2）。
  与 note 体系里旧 310P3 环境（driver 26.0.rc1、双物理设备）不同，本环境是
  虚拟化单设备。
- 驱动：25.5.0（/usr/local/Ascend/driver/version.info）；npu-smi 25.5.0。
- CANN Toolkit：9.1.0（/usr/local/Ascend/cann-9.1.0，timestamp 20260730_231653901）。
- 主机：aarch64 Linux，96 核，502GB 内存。Python 3.10.12（/usr/bin/python3），
  **无 numpy、无 pip、无 pip 缓存**（全系统 find 无 numpy 目录）。
- 设备占用：验证前后均健康、无残留进程，显存占用 737/22139MB。

## 3. 现有构建核对（复用，未重编）

- 构建根：/workspace/cannge-build-73865fc20.OSMg4G；Release 产物在 release/bin，
  日志 build.log。CMakeCache 确认：`CMAKE_HOME_DIRECTORY=/workspace/cannge-ggml`
  （当前 HEAD 73865fc20）、`GGML_CANNGE=ON`、`SOC_TYPE=Ascend310P3`、
  `CANN_INSTALL_DIR=/usr/local/Ascend/cann-9.1.0`、Release、tests/tools ON。
- 编译器：toolchain 内解包的 g++-11（11.4.0，aarch64）+ -B/-idirafter 标志。
- build.log 到 100% 完成（llama-bench Built target），其中 error/failed 命中
  均为 CMake 特性探测 Failed 与 ge_api_error_codes.h 路径字样，非真实错误。
- 产物时间 2026-12-05 06:02-06:07：libggml-cannge.so.1.2.0、test-backend-ops、
  llama-bench 均存在。**结论：产物对应 73865fc20，直接复用。**

## 4. 新增验证工具：status guard

工作区无现成 guard（全盘搜索仅源码内）。按 HARDWARE.md 在独立目录用现有
toolchain 构建（只建该目标，未动源码）：

```sh
mkdir -p /workspace/cannge-status-guard-build && cd /workspace/cannge-status-guard-build
cmake /workspace/cannge-ggml/ggml/src/ggml-cannge/tests \
  -DCMAKE_CXX_COMPILER=/workspace/cannge-build-73865fc20.OSMg4G/toolchain/root/usr/bin/g++-11 \
  -DCMAKE_CXX_FLAGS="-B/workspace/cannge-build-73865fc20.OSMg4G/toolchain/root/usr/lib/aarch64-linux-gnu/ \
    -B/usr/lib/gcc/aarch64-linux-gnu/11/ \
    -idirafter /workspace/cannge-build-73865fc20.OSMg4G/toolchain/root/usr/include/aarch64-linux-gnu \
    -idirafter /workspace/cannge-build-73865fc20.OSMg4G/toolchain/root/usr/include"
cmake --build . --target cannge-status-guard
# 产物 /workspace/cannge-status-guard-build/libcannge-status-guard.so（13296B）
```

## 5. 验证执行与结果

先 source 环境：`source /usr/local/Ascend/cann-9.1.0/set_env.sh`，`GGML_CANNGE_GRAPH=1`，
磁盘缓存与可选路径默认未开，工作目录 release/bin。

| 步骤 | 命令（摘要） | 退出码 | 结果 |
|---|---|---|---|
| 后端枚举 | `timeout -k 10 90 ./test-backend-ops support -o ADD --output console` | 0 | **通过**：枚举到 2 设备，CANNGE0（Ascend310P3，21066MB），ADD 支持表正常输出 |
| 数值对拍（首轮） | `LD_PRELOAD=<guard> timeout -k 10 300 ./test-backend-ops test -b CANNGE0 -o ADD,SCALE,SILU --output console` | 90 | **阻塞**：GEInitialize 失败（numpy 缺失），guard 按设计 exit 90；实际执行用例 0 |
| 诊断复跑 | 同上参数缩到 `-o ADD`，加 `ASCEND_GLOBAL_LOG_LEVEL=0 ASCEND_SLOG_PRINT_TO_STDOUT=1`，timeout -k 10 120 | 90 | 复现同一失败，取到 GE 侧错误链 |
| 数值对拍（补救后） | 同首轮命令 | 90 | **79 OK / 110 NS / 1 FAIL**：首个执行失败用例 `ADD(f16,type_b=f32,ne=[33,5,2,1])` E13025（user 660B vs op 1376B），guard exit 90 |
| ADD 混合类型复跑 | 同上 `-o ADD -p 'type_b=f32'`，timeout -k 10 300 | 90 | 0 OK / 6 NS / 1 FAIL：同一 E13025 复现，失败用例身份确认 |
| SCALE 复跑 | 同上 `-o SCALE`，timeout -k 10 300 | 90 | **3 OK / 4 NS / 1 FAIL**：`SCALE(f16,ne=[10,10,10,10])` E13025（user 20000B vs op 40032B），guard exit 90 |

首轮 guard stderr 证据：`ggml_cannge_prepare_plan: GE init failed: GEInitialize failed`；
`STRICT_STATUS: backend=CANNGE0 status=-1 nodes=1`；`node=out op=UNARY ne=[128,2,2,2]`。
即第一次 `ggml_backend_graph_compute` 返回 GGML_STATUS_FAILED(-1)，guard 触发。
**0 用例被执行、0 跳过**（失败发生在第一个用例）。

## 5.1 GE 依赖补救执行（用户授权，2026-12-05）

按 note-8 §3 执行（用户明示授权，覆盖本轮"不下载新依赖"原始约束）：

```sh
curl -sS https://bootstrap.pypa.io/get-pip.py -o /tmp/get-pip.py && python3 /tmp/get-pip.py
# pip 26.3 安装至 /usr/local/lib/python3.10/dist-packages（bootstrap.pypa.io 直连实测
# ~6KB/s，get-pip 内嵌 wheel 下载共耗时 ~12 分钟）
pip3 install -i https://repo.huaweicloud.com/repository/pypi/simple \
  "numpy<2" decorator sympy cffi pyyaml absl-py requests protobuf scipy attrs psutil
# 成功：numpy-1.26.4 等全套（23.6s）。镜像注记：mirrors.huaweicloud.com/pypi/simple
# 实测返回门户 HTML 非 PEP503 索引，pip 无法解析；repo.huaweicloud.com 为有效镜像
# （6MB/s 级）；tsinghua/aliyun 对本机 403。
```

安装后 `python3 -c "import numpy"` 通过；GE 初始化打通（图编译 graph_id=80 成功并
进入执行）。pip 警告 ms-service-profiler 26.0.0 缺 pandas/pydantic/tzdata——CANN
自带包自身的依赖投诉，与 GE 初始化无关，未处置。

## 5.2 两类 E13025 失败（本 HEAD 实测，新增）

**共性根因类**：GE 模型输出按 dtype 提升为 f32，而 ggml 输出 buffer 按 f16 绑定，
字节数不匹配（缺 Cast / IO 契约不一致），执行期 E13025 fail-fast。与 note-23 F10③
（"GE 输出随输入 dtype，未插 Cast"）同类；note-23 的 E13025 桶原是 GET_ROWS，
本类是 ADD/SCALE 上的不同实例，**本 HEAD（73865fc20）实测新发**。

1. `ADD(type=f16,ne=[33,5,2,1],...,type_b=f32)`：ggml 输出 f16 330 elems=660B，
   模型输出 f32 330 elems+56B 对齐=1376B；user 660+64 < 1376 → E13025。
   纯 f16 ADD（16 例）与纯 f32 ADD 全过；仅混合类型 f16+type_b=f32 触发。
2. `SCALE(type=f16,ne=[10,10,10,10],scale=2,bias=0,inplace=0,v=0)`：ggml 输出 f16
   10000 elems=20000B，模型输出 f32 40032B；user 20000+64 < 40032 → E13025。
   f32 SCALE 3 例全过。对照 note-23"SCALE f16 静默零"旧失败类：旧基线
   （@28558340a）是静默零值，本 HEAD 变为绑定期 fail-fast——失败模式演化，
   是否同一根因未验证。

OK 明细（82 例）：SILU f16/f32 非 inplace 14 例；ADD f16 16 例；ADD f32 其余 49 例；
SCALE f32 3 例。NS（114 例）均为门拒（SILU inplace、量化 dtype、bf16、f8、混合
广播等），口径同 note-16 §3，NS 不是失败。**两类失败已在 §10 修复并复验通过。**

## 6. GE 初始化失败根因链（ASCEND 调试日志，log 行号见 §7）

```
pywrapper.cpp:108      Traceback: tbe/__init__.py -> tbe/tvm/__init__.py
                       -> tbe/tvm/_ffi/__init__.py -> base.py
                       -> ModuleNotFoundError: No module named 'numpy'
cann_kb_pyfunc_mgr.cpp:98  PyObjectInit: Import repository_manager_log error
py_interface.cpp:28    PyObjectInit of CannKbPyfuncMgr Error!
cann_kb_api.cpp:24     Run PyInterfaceInit Error!
python_adapter_manager.cc:103  InitCannKB Call CannKbInit failed. Result = [3].
                               Init parameters: [Ascend310P3, 8, ]
python_adapter_manager.cc:52   Initialize AOE failed to call InitCannKB.
tbe_op_store_adapter.cc:1974   InitializeTeFusion InitTbeFunc failed to init tbe
fusion_manager.cc:118          Op store adapter manager init failed
ops_kernel_manager.cc:100      ErrorNo: 1343250441 (There is no valid so about
                               OpsKernelInfoStore or GraphOptimizer.)
                               PluginManager InvokeAll failed.
gelib.cc:222 / gelib.cc:160    OpsManager / GeLib initial failed (1343250441)
ge_api_v2.cc:311               GEInitializeImpl: ErrorNo: 1343229953
                               (GEInitialize Failed.) error code = 1343250441
```

结论：**GE 初始化依赖 TBE Python 栈，该环境 Python 3.10 缺 numpy → CANNKB/TeFusion
初始化失败 → GE OpsKernelInfoStore 插件不可用 → GELib 初始化失败 → GEInitialize
失败**。ACL 层不受影响（support 探测可正常查设备显存；SoC 识别经回退成功：
`InitChipTypeAndSocVersion: device type=4, soc version=Ascend310P3`）。

**更正（交叉引用）**：此失败是笔记已记载的已知环境坑，非新发现——note-8 §3
（环境初始化，容器重建后必做）与坑表（"GEInitialize 失败（InitCannKB import ...）|
缺 python 依赖"）、note-18 §2.2（"GEInitialize 失败的典型环境原因：缺 python 依赖
导致 InitCannKB import 失败，处置见 note-8 §3"）、note-12 §2.2（容器重建后必须重做
该初始化）均有一致记录。本轮交接阅读漏读了 note-8/note-12/note-18，致阻塞被当成
新问题排查；处置路径笔记早已给出（get-pip.py + `pip install "numpy<2" decorator sympy
cffi pyyaml absl-py requests protobuf scipy attrs psutil`）。本环境无 pip、无网络
保证，且用户本轮原始约束禁止下载新依赖/安装系统包，故**未安装**，停在阻塞点等
用户授权后按 note-8 §3 执行。

旁证（非致命警告，注意区分）：虚拟化驱动下 `drvGetMasterDeviceInTheSameOS`
ioctl 失败（devid=6）、`halGetSocVersion` ret=0xfffe（随后回退成功识别
Ascend310P3）、`CheckRealPath` 找不到 sink_file_mutex_0.cfg。这些在可正常工作的
support 探测中同样出现，不是本次阻塞的直接原因。

处置：note-8 §3 的标准初始化（get-pip.py + pip 全套依赖）已于同日经用户授权执行
（见 §5.1），GE 初始化打通，最小对拍按 HARDWARE.md 完成（§5.2）。

## 7. 日志与产物路径

- 首轮阻塞日志：/workspace/cannge-validation-logs/tbo-add-scale-silu.log
- GE 调试日志（72K 行）：/workspace/cannge-validation-logs/tbo-ge-debug.log
- 补救后对拍日志：tbo-add-scale-silu-rerun.log（79 OK/110 NS/1 FAIL）、
  tbo-add-f16-mixed.log（混合类型复现）、tbo-scale.log（3 OK/4 NS/1 FAIL）
- pip 安装日志：pip-install.log
- guard：/workspace/cannge-status-guard-build/（configure.log、build.log、libcannge-status-guard.so）
- ASCEND 侧日志：/root/ascend/log/run/plog/plog-35325_20261205062748254.log（阻塞运行）、
  plog-34918（support 探测，含 drvGetMasterDeviceInTheSameOS 警告）
- 构建复用：/workspace/cannge-build-73865fc20.OSMg4G/{release,build.log}

## 8. 文件改动与凭证纪律

- cannge-ggml：**6 个文件未提交改动**（全部在 ggml/src/ggml-cannge/ 内，见 §10.2 与 §11.3），
  等用户授权 commit；cannge-handoff-notes：本 note（未提交）。
- 新建（checkout 外）：/workspace/cannge-status-guard-build/、/workspace/cannge-validation-logs/、
  /workspace/cannge-model-check/、本 note。/root/.ssh/known_hosts 新增 3 条 GitHub 官方主机公钥条目
  （ssh-keyscan 实测指纹与 GitHub 官方文档一致：RSA SHA256:uNiVztksCsDhcc0u9e8BujQXVUpKZIDTMczCvj3tD2s、
  ECDSA SHA256:p2QAMXNIC1TJYWeIOttrVc98/R1BUFWu3/LiyKgUfQM、
  Ed25519 SHA256:+DiY3wvvV6TuJJhbpZisF/zLDA0zPMSvHdkr4UvCOqU）。
- **环境改动（用户授权）**：
  - pip（装至 /usr/local/lib/python3.10/dist-packages）：GE 依赖 numpy-1.26.4 等（§5.1）；
    torch 2.14.1、transformers 5.20.2、sentencepiece（§13.1 模型转换用）。
  - dpkg（本地 deb 无下载）：linux-libc-dev、libc6-dev（§11.2 第一轮授权）、
    g++-11、libstdc++-11-dev（§11.2 第二轮授权）。dpkg 状态 iU（unconfigured，
    因系统 libc6 补丁版本差），**头文件落盘可用，未升级系统 libc6**。
- 克隆命令使用专用密钥 + ssh.github.com:443 + 严格主机密钥校验（BatchMode）：
  `GIT_SSH_COMMAND="ssh -i /root/.ssh/id_ed25519_kokerzhou_llama_cpp -o IdentitiesOnly=yes \
   -o BatchMode=yes -o StrictHostKeyChecking=yes" git clone --single-branch \
   --branch cannge-handoff-notes git@github.com:KokerZhou/llama.cpp.git /workspace/cannge-handoff-notes`
- 未 commit、未 push（等用户明示）。全程未新建网关连接、未动现有 SSH 长连接、
  未改驱动/CANN/网络配置；验证结束后设备健康、泄漏 forkserver 孤儿已清理。

## 9. 未验证项

- 本轮发现的修复复验口径外的剩余项见 §10.4（GLU 双输入潜在同问题、其余算子
  对拍、模型级对拍、恢复检查、可选路径、benchmark、910/旧 310P3 环境复跑）。
- test-backend-ops 其余算子对拍（含 310P3-RESULTS.md 记录的历史通过集：
  MUL_MAT 严格 m=16,n=.,k=256、CPY/CONT/SET_ROWS、rope-heads.txt、
  matmul-projection.txt 三 fixture）——本轮最小集覆盖 ADD/SUB/MUL/DIV/SCALE/SILU，
  首轮失败后按 guard 纪律停在首个失败；修复后复跑见 §5 与 §10.3。
- 模型级 prompt/decode 与 CPU 对拍（model-check.cpp + compare-logits.py）。
- 恢复检查、磁盘编译缓存冷热对比、scatter/GEMV 等可选路径。
- llama-bench 性能测量（本轮按指示不批量跑 benchmark）。
- 910 端状态：本轮按纪律未建任何新连接，未探测。

## 10. elementwise dtype 提升修复（2026-12-05，用户指示完成后端）

按用户"完成 CANNGE 后端"指示，修复 §5.2 锁定的两类失败。改动未 commit，等用户授权。

### 10.1 根因（两阶段定位）

- **阶段一（E13025）**：混合 dtype 用例 GGML 输出 buffer 按 f16 绑定，GE 模型输出
  f32——等形混合 ADD 在 GE 提升为 f32 计算（1376B vs 660B），SCALE f16 因 f32
  scalar 同理（40032B vs 20000B）。仅结果插 Cast 后消除 E13025。
- **阶段二（NMSE 振荡）**：结果插 Cast 后，广播用例
  `ADD(f16,ne=[1,1,1,1],nr=[256,5,2,1],type_b=f32)`（f32 标量广播到 f16 数组）在
  1e-7 NMSE 阈值附近振荡（3 次随机运行：OK/FAIL 1.71e-7/OK）。等形混合 ADD 则
  与 CPU 逐位一致稳定通过。结论：GE 的提升行为是**算子与形状依赖**——等形混合
  f32 计算、广播标量 f16 计算（双重舍入）；Swish(f16, f32 scalar) 保持 f16（SILU
  f16 全过）。ggml-cpu 语义：两操作数先转 f32、运算后转回 src0 dtype
  （ggml-cpu binary-ops.cpp vec_binary_op_contiguous）。

### 10.2 修复内容（ggml/src/ggml-cannge/ 内，未 commit）

| 文件 | 改动 |
|---|---|
| elementwise.cpp | binary lambda（ADD/SUB/MUL/DIV）与 SCALE：两输入 cast 到提升 dtype（任一为 f32 则 f32）后运算，结果再 cast 回 node dtype——强制与 CPU 参考相同的 f32 计算 |
| graph-build-priv.h | `cast_if_needed` 提升为共享 static inline（含 note-52 注释），供 mul-mat/elementwise 复用 |
| mul-mat.cpp | 删本地 static 副本（纯移动，行为无变化） |
| graph-build.h | EMIT_VERSION 5 → 7（同一图降低语义变化，磁盘缓存键失效防护） |
| tests/API-AUDIT.md | 追加"Elementwise dtype promotion, 2026-12-05"观测记录（版本钉死、区分观测与契约） |

### 10.3 复验（同 guard + 外部 timeout 口径，独立进程）

| 用例集 | 结果 | 退出码 |
|---|---|---|
| ADD,SCALE,SILU | **96 OK / 133 NS / 0 FAIL**（原两类失败用例全过） | 0 |
| SUB,MUL,DIV（lambda 回归） | **209 OK / 237 NS / 0 FAIL** | 0 |
| 广播 ADD 混合用例（原振荡） | 连跑 4 次全过（确定性） | 0 |

日志：tbo-fix2-add-scale-silu.log、tbo-fix2-sub-mul-div.log、tbo-fix-add-scale-silu.log
（中间态 v1，NMSE 振荡证据）、tbo-fix-add-bcast-dbg.log（v1 广播单跑）、
rebuild-fix.log / rebuild-fix2.log（两次重建，均零错误）。

### 10.4 未验证/后续

- GLU 双输入链（`Mul(Swish(es0), es1)`）同型混合输入潜在同问题，本轮无失败用例
  覆盖，留作后续证据收集（已记入 API-AUDIT.md）。
- 其余算子对拍（MUL_MAT 严格集、CPY/CONT/SET_ROWS、rope-heads.txt、
  matmul-projection.txt fixture）、模型级对拍、恢复检查、可选路径、benchmark
  未跑。
- 改动仅本机复验过（DevEnv_094104，driver 25.5.0），910 端与旧 310P3 环境
  （driver 26.0.rc1）复跑未做。

## 11. GLU 取证、SwiGlu 编译环境补齐与 GEGLU_QUICK 修复（2026-12-05 同日补记）

### 11.1 GLU 算子现状（guard + 外部 timeout）

| 批次 | 结果 | 说明 |
|---|---|---|
| GLU,SWIGLU,GEGLU,GEGLU_ERF,GEGLU_QUICK,REGLU（首轮） | 2 OK / 10 NS / 1 编译失败 | SwiGlu 内核 TBE 编译失败 E40021：`fatal error: 'stdio.h' file not found` |
| 补 libc 头后 | 2 OK / 10 NS / 1 编译失败 | 变为 `'cstdint' file not found`（swi_glu.cpp -> sys_macros.h） |
| 补 g++ 头后 | 12 OK / 166 NS / 2 FAIL | GEGLU_QUICK f16/f32 NMSE 3.4e-6/3.83e-6 |
| GEGLU_QUICK 修复后 | **15 OK / 166 NS / 0 FAIL** | 全过（含 SWIGLU split 双输入） |

### 11.2 SwiGlu 编译环境补齐（两次用户授权，均为本地 deb 无下载）

- bisheng（clang 15.0.5）默认搜索 `/usr/local/include`、`/usr/include/aarch64-linux-gnu`、
  `/usr/include`，本环境无 libc6-dev/libstdc++-dev → 预编译阶段 `-includestdio.h`
  （kernel_info_infer.py:568 特性检查）失败；ascendc_common_utility.py:174 编译器经
  `shutil.which("bisheng")` 定位，无自定义 include 注入点（clang 不读 C_INCLUDE_PATH）。
- `dpkg -i` 本地 toolchain 目录 deb：libc6-dev、linux-libc-dev（第一轮授权）；
  g++-11、libstdc++-11-dev（第二轮授权）。dpkg 状态 iU（unconfigured）：libc6-dev 2.35-0ubuntu3.18
  依赖系统 libc6 2.35-0ubuntu3.18 而系统为 3.15，libstdc++-11-dev/g++-11 随之链式
  unconfigured——**头文件全部落盘且 bisheng 编译 stdio/cstdint 验证通过**，不升级系统 libc6。
- 未用 workaround：C_INCLUDE_PATH（clang 不支持）实测无效；ccache 包装未采用。

### 11.3 GEGLU_QUICK 修复

`GGML_GLU_OP_GEGLU_QUICK` 原映射 `FastGelu`，实测对 ggml-cpu gelu_quick
（`x*sigmoid(1.702x)`，vec.h `ggml_v_gelu_quick`）NMSE 3.4e-6/3.83e-6 > 1e-7 阈值。
FastGelu 定义差异被证伪。改为元语实现：`Sigmoid(first * 1.702) * first`，f32 计算后
cast 回输出 dtype（同 SCALE 先例）。EMIT_VERSION 8→9。GLU 集复验 15/166/0 全绿。
UNARY 分支 GELU_QUICK 同步元语化（同一公式，未独立复验）。双输入 GLU dtype 提升
问题经取证不存在（SWIGLU split 过）。

## 12. RMS_NORM 算子级现状（2026-12-05 同日补记）

- 总 121 用例：60 supported（全 f32）+ 61 NS（bf16 全 NS + inplace NS，F8 已知）。
- **60/60 supported 全 OK**（guard + timeout），与 note-16 基线同口径方向吻合。
- 环境坑：cgroup v1 内存上限 8GB（`/sys/fs/cgroup/memory/memory.limit_in_bytes`），
  plan 缓存随图累积导致两次 OOM kill（`memory.events: oom_kill` 实证）；按 dtype/形状
  分批复跑（f32 53 OK 一批 + 尾部 7 个 `[N,3,2,1]` eps=1e-6 家族一批）绕开。
  此为环境约束记录，非后端缺陷。

## 13. Qwen3-0.6B 冒烟与环境瓶颈分析（2026-12-05 同日补记）

### 13.1 执行与结果

模型：shared_assets 无 notes 指定的 Qwen3-4B-Instruct-2507-F16 GGUF，只有 MiniCPM 多模态
GGUF 与 Qwen3-0.6B HF——按同架构取 Qwen3-0.6B 自转 GGUF F16（1.5G，311 tensors，
`convert_hf_to_gguf.py`，新增 pip 依赖 torch 2.14.1/transformers 5.20.2/sentencepiece）。

- **CPU 轮：通过**（2 轮 logits 全写出，`model-check MODEL CPU cpu-logits.bin`，exit 0）。
- **CANNGE0 轮（MODEL_CHECK_NGL=1，部分 offload）：通过**——2 轮 × 10 步 decode 全部完成
  （exit 0），`compare-logits.py` 判定 **passed=true**：shape [2,10,151936]、finite、
  NMSE 逐步 ~2-8e-14（限 1e-5）、device repeat=0（限 1e-6）、top-1 一致。
- **全 offload 与 NGL=2/4/6：tg 编译阶段 cgroup OOM**（各 1 次 pp 完成 + CHECK step=0 后死亡）。
  上限实测 ≈ 1 层 offload（数个 CANNGE split）。

### 13.2 代码审查结论（用户指示，四条路径，未在 ggml-cannge 发现 bug）

| 路径 | 结论 |
|---|---|
| supports.cpp 门 | 拒绝日志实证：MUL_MAT 对齐门（note-20 F3）、GET_ROWS 单行门（note-31）、CONT 需 CONT_NC——**与笔记记载的保守决策一致，非误判**。114 splits 是模型架构+文档化设备约束的后果 |
| plan-key.cpp | 键基于内容（op/flags/形状/步长/op_params/结构关系/端口/options），walk 分配 id 地址无关，**不含 tensor 名**——同形状层共享签名，plan 去重正确 |
| context.cpp 驱逐 | evict_oldest_plan：drain stream → ge->remove → release_buffers → erase，256 上限；retired 上下文 drain 后逐资源清理——无滞留 bug |
| ge.cpp 锁 | 仅 GEInitialize/GEFinalize 引用计数互斥锁，编译路径无锁——**后端侧无死锁可能** |
| graph.cpp 分配 | in_arena 按图 IO 字节累加（每图有界），staging 为 device 内存（不占宿主 RSS）——无超量分配 bug |

### 13.3 OOM 机制（CANN 编译框架 + 环境，非后端 bug）

- cgroup v1 8GB（`hierarchical_memory_limit=8589934592`，`memory.events: oom_kill` 实证）。
- 每 split 的 GE 编译扇出 python 编译进程（model-check 内嵌 pywrapper python 起 forkserver
  server + workers，实测 ~12/split、RSS ~0.4-1.1GB 逐个增长），逐 split 顺序编译但 worker
  **跨 split 累积不回收**（ppid 链：model-check → forkserver server → workers；主进程死后
  server 成孤儿）。约 2 个 split 即可顶到 8GB。
- **knob 无效**：TILINGKEY_PARALLEL_JOB（ascendc_compile_base.py:207 管 make -j）、
  ASCENDC_PAR_COMPILE_JOB、CANN_KNOWLEDGE_BANK_PROCESS_NUM/MAX_COMPILE_CORE_NUMBER
  （route.py:301 管 route task_distribute 数，默认 8）、taskset（管 affinity 分支）——实测
  worker 数均不受压制，spawn 源在 GE 内嵌 python FE 编译扇出，非这些池。
- 磁盘缓存（`GGML_CANNGE_GE_CACHE_DIR`）有效但推进慢：tg 编译未完成即 OOM，缓存不了后续
  split（~12 项封顶）。pp 图可缓存并复跑执行（warm run step=0 秒过）。
- pp（bs=64）编译+执行可在内存内完成；tg（bs=1）编译在 pp 残留（plan 缓存+worker 泄漏）
  基础上溢出——NGL=1 时 tg 图足够小、编译 worker 少，故全冒烟通过。
- 结论：CPU 冒烟通过；**CANNGE0 冒烟在 NGL=1 部分 offload 下通过（mixed split 合法场景，
  对拍 passed）**；全 offload 被环境内存（8GB cgroup）阻塞。NGL=1 证明设备执行与 CPU
  对拍正确（用户判断正确：0.6B 可跑）。

## 14. GQA 碎片化根因与 BMM 修复（2026-12-05 同日补记，用户指示"找代码问题"）

### 14.1 根因定位（全程实测，用户判断正确：是我们代码的问题）

Qwen3-0.6B 为 GQA（q 16 头 / kv 8 头，2:1）。`supports.cpp:203` 门要求批维**精确相等**，
而 ggml mul_mat 支持批维广播语义（ggml-cpu.c:1256 `i02 = i12 / r2`，q 头 h→kv 头 h/R
连续块映射）。于是每层 kq/kqv matmul 落 CPU，`[SPLIT]` dump 实测每层 ~4 边界 → 28 层
碎成 pp=114 / tg=116 个 GE 图。碎片使编译量放大到不可承受（见 14.3）。

### 14.2 修复（已实现并复验 splits 收敛）

| 文件 | 改动 |
|---|---|
| supports.cpp | 批维门由精确相等放宽为"ne[3] 相等且 weights->ne[2] 可整除 input->ne[2]"（广播兼容） |
| mul-mat.cpp | BMM 路径新增 G-major 扩头：kv `Reshape{B,G,1,N,K}` → `BroadcastTo{B,G,R,N,K}`（size-1 轴复制成连续块），q `Reshape{B,G,R,M,K}` → BMM → 输出 reshape 回 node 形状。小图，语义 = ggml-cpu |
| graph-build.h | EMIT_VERSION 9 → 10 |

splits 实测收敛链：**pp 114 → 58（GQA BMM 修复）→ 2（GGML_CANNGE_CONT_NC 合并非连续
CONT）**；tg 116 → 4（GGML_CANNGE_GQA=all 走 note-48 g-major GEMV）。修复前：pp=114/tg=116。

### 14.3 全 offload 仍 OOM 的机制（CANN 编译框架，非后端 runtime）

- 修复后 pp=2/tg=4 splits 仍 OOM（tg 编译阶段 cgroup kill，`memory.events: oom_kill` 实证）。
- **实测分解**：编译期 ~169-194 个 python 编译子进程（RSS 各 ~135-550MB 逐个增长，
  **聚合 ~23-26GB**，model-check 本体仅 ~540MB）——TBE/python kernel 编译扇出
  （model-check 内嵌 pywrapper python 起 forkserver server + workers）。
- **knob 全无效**（逐个试并溯源）：TILINGKEY_PARALLEL_JOB（ascendc_compile_base.py:207
  管 make -j）、ASCENDC_PAR_COMPILE_JOB、CANN_KNOWLEDGE_BANK_PROCESS_NUM /
  MAX_COMPILE_CORE_NUMBER（route.py:301 管 route task_distribute 默认 8）、taskset
  affinity、**MAX_COMPILE_CORE_NUMBER（GE 官方文档 docs/en/user_guides/env_vars/
  MAX_COMPILE_CORE_NUMBER.md，默认 1，管任务生成 taskdef 线程——不同层）**、
  GGML_CANNGE_GE_CACHE_DIR 磁盘缓存。FE 编译扇出线程数在 fusion manager（C++），
  GE 源码未见对应 env knob。
- forkserver server 非 daemon（route.py:137 daemon=False）跨编译累积不回收；主进程被
  OOM kill 后成孤儿，进一步加剧。
- 结论：1129 节点模型图的 CANN FE 编译需 ~23-26GB 编译侧内存，**本环境 8GB cgroup
  不可行**。NGL=1（~40 节点）通过（§13.1 对拍 passed）——后端 runtime 与数值正确。

### 14.4 状态与遗留

- pp（bs=64）编译+执行可达（CHECK step=0），tg 编译在 pp 残留（plan 缓存+worker 泄漏）
  基础上溢出。pp=2/tg=4 splits 时同结局。
- harness `MODEL_CHECK_NGL` env 已支持部分 offload 复跑。
- GE 源码已浅克隆至 /tmp/ge-src（b093ed42），本节约束与 MAX_COMPILE_CORE_NUMBER 文档
  均以其为据（T3）。
- 遗留：全 offload 冒烟需更大编译侧内存环境；GQA knob（tg g-major GEMV）与 CONT_NC
  为 opt-in，依 README 需独立 device 验证（本轮仅环境取证，未改默认）；EMIT 10 改动未 commit。

## 15. GE/Python/编译器机制澄清与 aclnn 更正（2026-12-05 同日补记，联网调研+GE 源码+SDK）

### 15.1 GE/Python 双向调用链（完整追溯）

```
GE C++ (ge_executor / graph_manager / fusion_manager / runtime)
  └─ py_decouple.cc : dlsym(RTLD_DEFAULT,"Py_Initialize") 加载 libpython
      → Py_Initialize 起内嵌 Python 解释器（每 GE 进程一个）
      → py_wrapper.cc : TE_PyImport_ImportModule("te_fusion.log_util"/"tbe")
      → Python 框架加载：tbe/__init__ → tvm/__init__ → numpy/scipy（~135-550MB/worker）
  └─ FE 编译线程池（graph_manager.cc:1179 thread_num=16 硬编码 +
     op_impl_type_judge.cc:66 thread_num=8 硬编码，均无 env 覆盖）
     逐算子 → pywrapper → PyObject_CallObject(compile_op)
     → 起一个 Python 编译子进程（每算子一个，加载 numpy/tvm 框架）
     → route.py RouteServer : multiprocessing forkserver server
       + task_distribute worker × cann_kb_proc_num（默认8，CANN_KNOWLEDGE_BANK_PROCESS_NUM 可压到2）
       + daemon ×1
     → compile_op.py / ascendc_compile_base.py 生成 .cce C 源码
     → gen_compile_cmd_v220/c310 : [bisheng, -c, -O3, <opts>, src.cce,
        --cce-aicore-arch=dav-m200, -D__DAV_C310__, --cce-aicore-only,
        -o <out.o>, -mllvm <opts>, -std=c++17]
     → run_cmd_inner → run_cmd_ascendc → subprocess → bisheng
     → te_<op>_<hash>.o → AICore M-200（dav-m200）执行
```

forkserver ~169 ≈ ~42 并发编译子进程 ×（1 server + 2 worker + 1 daemon）。每子进程加载
~135-550MB numpy/tvm 框架 → 聚合 PSS ~4.65GB = 编译侧内存大头。`CANN_KNOWLEDGE_BANK_PROCESS_NUM`
只省每 server 的 worker 数，省不了 ~42 个 server 本体（由 FE 硬编码线程池驱动）。

### 15.2 编译器/源码/产物格式澄清（纠正"两类三类编译器"的错觉）

**编译器只有一个家族**：`bisheng = ccec`（同在 `tools/bisheng_compiler/bin/`，
`--version` 输出完全相同 = clang 15.0.5，aarch64 目标）。配套 cce-ld/lld/llvm-ar。
Python TBE/TVM 只是**源码生成器**（产 .cce C 源码），不是编译器。

| 维度 | 内容 |
|---|---|
| 实现源码格式（2 种） | TBE dynamic `.py`（Python DSL 实现，arch20/310P3 主流）<br>AscendC `.cpp`（C++ AscendC 实现，arch35/新产品） |
| 产物格式（4 种） | ge::Graph（GE IR，ES/raw GE 构图）、.cce（CCE C 源，Python 生成中间产物）、kernel `.o`（te_<op>_<hash>，AICore 二进制，目标 dav-m200）、unified_bank static kernel（预编译内核包，免编译） |
| 生产链（3 条） | 链1 TBE Python：ES 构图 → Python TBE 生成 .cce → bisheng/ccec 编译 → kernel .o（310P3 主流）<br>链2 AscendC：构图 → AscendC .cpp 直接喂 bisheng/ccec → kernel .o（arch35）<br>链3 静态内核：unified_bank static kernel 预编译，运行时免编译 |

### 15.3 arch 映射（310P3 定位）

`Ascend310P3.ini`：`SoC_version=Ascend310P3`、`Short=Ascend310P`、`AIC_version=AIC-M-200`、
`CCEC_AIC_version=dav-m200`、`Arch_type=1`、`NpuArch=2002`、core=AICore+VectorCore+CubeCore。
AscendC impl 按 arch 分目录（arch20/32/35），**310P3=arch20 几乎无 AscendC 覆盖**
（batch_mat_mul_v3 的 ascendc 只在 arch35），故 310P3 算子被迫走 TBE Python（dynamic .py）。

### 15.4 aclnn 更正（推翻"aclnn 绕 Python"的过度断言）

- aclnn ops 经 `op_compile_processor`（`ge.jit_compile` 默认 enable）JIT 编译，**同一个
  op_compile 框架**：AscendC impl → bisheng；TBE impl（310P3）→ **Python→ccec**。
  所以 **310P3 上 aclnn 的 TBE 算子也走 Python**，不走 bisheng 源码生成——我之前说
  "aclnn 绕 Python"错了。
- aclnn 真正的优势不是绕 Python，而是：①静态内核 ops（unified_bank）免编译（覆盖待核实）；
  ②**编译逐算子串行（bounded concurrency），躲开 GE FE fusion fanout（~169 并发
  python worker ~4.65GB）**。所以 aclnn 编译侧内存有界（~1-2GB），不是绕 Python，是不 fanout。

### 15.5 "多层模型"简化（ES->GE->acl->CPU 链）

原 8 档梯子（note-15）按调研砍为 **3 档**：

```
GE 编译产物（首选 ES 构图；兜底写法 raw GE GetCGraphBuilder）
   └ 内部子档：ES 原生 -> ES 组合（无原生拼元语）-> GE 切分（编译失败预留）
<-> aclnn eager（独立后端 GGML_CANN，绕开 fanout 但 TBE impl 也走 Python，静态 ops 免编译，off in build）
<-> CPU（调度器兜底）
```

- **ES 与 GE 合并为一档**（note-3 D4:82：同为 ge::Graph、同一 CompileGraph→LoadGraph→Execute
  链路、同一 Python TBE 栈——选 ES 还是 raw GE 只是选写法，不是选执行层）。档1x 变体冻结、
  档3 GE 内手写、档7 eager 手写（均 hold 占位）降为附录"未来选项"，不占档号。
- **aclnn eager 是独立后端 GGML_CANN**（两后端独立共存，由调度器切），属"调度器级后端选择"
  而非 CANNGE 内部回退；310P3 上其 TBE impl ops 也走 Python，静态 ops 免编译。
- **GE 磁盘缓存（warm）免运行时 Python 编译**：一次冷编译缓存后 warm run 免 Python，是执行注记
  非梯子档。
- **GE 路径固有代价注记**：310P3 上 GE 编译产物 = Python TBE 栈（~169 worker ~4.65GB，
  fanout 无 knob）。

### 15.6 后端四条路径代码 review 结论（用户指示，未在 ggml-cannge 发现 bug）

| 路径 | 结论 |
|---|---|
| supports.cpp 门 | MUL_MAT 对齐门（note-20 F3）、GET_ROWS 单行门（note-31）、CONT 需 CONT_NC——与笔记记载的保守决策一致，非误判 |
| plan-key.cpp | 键基于内容（op/flags/形状/步长/op_params/结构/端口/options），walk 分配 id 地址无关，不含 tensor 名——同形状层共享签名，plan 去重正确 |
| context.cpp 驱逐 | evict_oldest_plan：drain stream → ge->remove → release_buffers → erase，256 上限；retired 上下文 drain 后逐资源清理——无滞留 bug |
| ge.cpp 锁 | 仅 GEInitialize/GEFinalize 引用计数互斥锁，编译路径无锁——后端侧无死锁可能 |
| graph.cpp 分配 | in_arena 按图 IO 字节累加（每图有界），staging 为 device 内存（不占宿主 RSS）——无超量分配 bug |
