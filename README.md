# PyTorch 2.14.1 CUDA-Compatible Build

Requirements: Linux x86_64, PPU driver, Docker; SDK 2.2.1 / CUDA 13.0 / Python 3.12.
Default dual-architecture build: `8.0a;8.9`.

Run the steps in order in Bash, using the same shell for each environment. Use a separate source directory from SAIL builds.

宿主机若使用 tcsh，先运行 `bash`。默认在原仓库的 `pytorch/` 内装配和构建，产物为 `pytorch/build/`、`pytorch/dist/` 和 `pytorch/compile.log`；不复制源码到其他目录。SDK 2.2.1 CUDA-compat 构建直接使用下面的 SDK 镜像，不再维护 `Dockerfile.sdk2.2.1-cuda-compat`；`docker/` 中两个 SDK 2.2.2 release Dockerfile 保留，不属于本节构建流程。

第 1 节仅用于尚未应用兼容补丁的新源码树；已有已装配或已转换的源码树应跳过初始化和补丁应用，直接检查依赖后构建，不要重复更新子模块。

## 1. Prepare Sources (Host)

If you already have the deployment repository, enter it and skip the deployment `git clone` and `cd pytorch-cuda-compat` commands below.

```bash
set -euo pipefail

git clone --depth 1 --single-branch -b v2.14.1 \
  https://github.com/flytiger-eco/pytorch-for-sail.git pytorch-cuda-compat
cd pytorch-cuda-compat
export COMPAT_ROOT="$PWD"

# Fully initialize pytorch, check out the gitlink pin, validate/apply patches, and initialize nested dependencies.
# Use setup.sh for initial assembly; it rejects patched worktrees without automatically cleaning or resetting them.
bash scripts/setup.sh
git -C pytorch show -s --format='%H %s' HEAD
test "$(git -C pytorch rev-parse HEAD)" = "$(git rev-parse HEAD:pytorch)"
```

转换前，子模块状态每行应以空格开头；`-` 表示未初始化、`+` 表示 HEAD 偏离锁定节点、`U` 表示冲突。遇到这些状态先处理，再继续。不要用 `--remote` 代替上述锁定节点初始化。

Resolve any command failure before continuing.

The `pytorch` submodule is pinned: `.gitmodules` records branch `v2.14.1` and
the gitlink records the exact commit. `scripts/setup.sh` assembles from the
pinned node by default; set `FOLLOW_UPSTREAM=1` to track the latest branch tip
instead. `pytorch` 必须全量克隆，不使用 `--depth`，保证可检出落后于分支 tip 的历史 pin。
默认源码位置为当前部署仓库的 `pytorch/`；只有显式设置 `WORK` 才在 `$WORK/pytorch` 装配独立 checkout。
To bump the pin after upstream advances:

仅在未应用兼容补丁、工作树干净的专用 checkout 中执行以下更新；保存原工作后重新装配新源码树，核对四个兼容补丁仍可应用，再提交新的 gitlink。不要对已转换的构建树执行此操作。

```bash
git submodule update --remote pytorch   # check out the latest v2.14.1 tip
git add pytorch
git commit -m "chore: bump pytorch submodule to <new-sha>"
```

## 2. Start the Container (Host)

容器名称可自行设置，例如 `torch-2.14.1-sm80a-dh`。名称已存在时先检查旧容器，保留其数据或换名，不要直接删除。

```bash
SDK_IMAGE=pkg.flytiger-eco.com/docker_release/ppu:sdk2.2.1-cuda13.0-ubuntu24-py312-20261103
CONTAINER_NAME="${CONTAINER_NAME:-torch-cuda-compat-build}"

DEVICE_ARGS=()
for device in /dev/alixpu* /dev/alixpu-caps/* /dev/alixpu-caps-imex-channels/*; do
  if [ -c "$device" ]; then DEVICE_ARGS+=(--device "$device"); fi
done

docker pull "$SDK_IMAGE"
docker run --name "$CONTAINER_NAME" -dit --entrypoint /bin/bash --shm-size=8g \
  "${DEVICE_ARGS[@]}" \
  -v "$COMPAT_ROOT:$COMPAT_ROOT" -e "COMPAT_ROOT=$COMPAT_ROOT" \
  -w "$COMPAT_ROOT/pytorch" "$SDK_IMAGE"
docker exec -it "$CONTAINER_NAME" bash
```

Run the remaining steps inside the container. Source directory: `$COMPAT_ROOT/pytorch`，与宿主机使用相同路径和原源码。

宿主机源码由普通用户所有、容器以 root 运行时，Git 可能报告 `detected dubious ownership`。仅对自己可信的挂载目录，在容器内按 Git 报错提示登记精确的 `safe.directory`；不要全局信任所有目录。父仓库一并挂载，确保 submodule 的 `.git` 引用可访问。

默认直接在原目录构建；NAS 的小文件检出和编译可能较慢，但不会自动迁移源码或另开构建目录。

## 3. Install Dependencies and Set Up the Environment (Container)

### 3.1 Install Build Dependencies

MKL dependency versions must match the image.

该镜像默认 pip 源可能缺少 `scikit-build-core>=1.0`；下面显式使用公共 PyPI。若使用其他镜像源，先确认其包含所需版本。

```bash
set -eo pipefail
export DEBIAN_FRONTEND=noninteractive PIP_BREAK_SYSTEM_PACKAGES=1
export PIP_INDEX_URL=https://pypi.org/simple
apt-get update
apt-get install -y --no-install-recommends \
  build-essential ca-certificates git ccache cmake ninja-build patch pkg-config \
  python3-dev libffi-dev libssl-dev libopenblas-dev libjpeg-dev libpng-dev \
  libgflags-dev libgoogle-glog-dev libprotobuf-dev protobuf-compiler libsndfile1-dev
python3 -m pip install 'numpy<2' 'scikit-build-core>=1.0' \
  'setuptools>=77.0.3,<82' 'sympy>=1.13.3' 'networkx>=2.5.1' \
  filelock jinja2 'fsspec>=0.8.5' pyyaml six requests pytest pytest-timeout

python3 -m pip install --ignore-installed \
  'packaging>=24.2' 'typing-extensions>=4.15,<5'
python3 -m pip install 'intel-openmp==2021.1.1' 'tbb==2021.1.1'
python3 -m pip check
```

### 3.2 Install the NCCL Compatibility Package

1. Download the PPU package matching the container from the [NCCL download page](https://www.flytiger-eco.com/download?businessType=NCCL): **Ubuntu 24.04 / x86_64 / SDK 2.2.1 / CUDA 13.0**.
2. Save it to `$COMPAT_ROOT/pkgs/` on the host and follow the package instructions at the same path inside the container. Skip this if a matching version is already installed.
3. The commands below use `/usr/local/pccl`. For another installation path, adjust `source`, `NCCL_INCLUDE_DIR`, and `NCCL_LIB_DIR`.

本次指定镜像已包含 `/usr/local/pccl/envsetup.sh`、`nccl_wrapper/include/nccl.h` 和 `nccl_wrapper/lib/libnccl.so`，可跳过下载；第 3.3 节会检查头文件与库是否存在。

### 3.3 Set Up the Build Environment

Run this block whenever you enter the container. Architecture settings:

| Target Device | `TORCH_CUDA_ARCH_LIST` |
|---|---|
| All three devices (default dual-architecture build) | `8.0a;8.9` |
| Zhenwu M890 / M890P | `8.9` |
| Zhenwu 810 | `8.0a` |
| Zhenwu 810E | `8.0a` |

```bash
set -eo pipefail
cd "$COMPAT_ROOT/pytorch"
export PIP_BREAK_SYSTEM_PACKAGES=1
source /usr/local/PPU_SDK/envsetup.sh
source /usr/local/pccl/envsetup.sh
export CUDA_HOME=/usr/local/PPU_SDK/CUDA_SDK
export CUDA_PATH="$CUDA_HOME" CUDA_TOOLKIT_ROOT_DIR="$CUDA_HOME"
export CUDACXX="$CUDA_HOME/bin/nvcc" PATH="$CUDA_HOME/bin:$PATH"

export NCCL_INCLUDE_DIR=/usr/local/pccl/nccl_wrapper/include
export NCCL_LIB_DIR=/usr/local/pccl/nccl_wrapper/lib
export LD_LIBRARY_PATH="$NCCL_LIB_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
test -f "$NCCL_INCLUDE_DIR/nccl.h"
test -e "$NCCL_LIB_DIR/libnccl.so"

export USE_PPU=1 USE_CUDA=1 USE_SAIL=0
export USE_PCCL=0 USE_NCCL=1 USE_SYSTEM_NCCL=1
export USE_FLASH_ATTENTION=1 USE_FLEX_FLASH_ATTENTION=0 USE_ELEMENTWISE_OPT=0
export BUILD_TEST=1 MAX_JOBS=128
export TORCH_CUDA_ARCH_LIST="8.0a;8.9"
export TORCH_BUILD_DIR="${TORCH_BUILD_DIR:-build}" TORCH_WHEEL_DIR="${TORCH_WHEEL_DIR:-dist}"
export PYTORCH_BUILD_VERSION=2.14.1 PYTORCH_BUILD_NUMBER=0

unset TORCH_COMPAT_DERIVED_DIR
export TORCH_COMPAT_INPLACE=1

# Reuse the installed six module to avoid NNPACK's unbounded download from the old PyPI domain.
SIX_SOURCE_DIR="$(python3 -I -c 'from pathlib import Path; import six; print(Path(six.__file__).parent)')"
test -f "$SIX_SOURCE_DIR/six.py"
export CMAKE_ARGS="${CMAKE_ARGS:+$CMAKE_ARGS }-DPYTHON_SIX_SOURCE_DIR=$SIX_SOURCE_DIR"
```

单架构 `sm80a` 构建时，将上面的架构设置改为 `export TORCH_CUDA_ARCH_LIST="8.0a"`；不要将 `8.0a` 目标替换为普通的 `8.0`，也不要使用 `sm80a` 作为架构串。

默认使用原源码中的 `build/` 和 `dist/`，同架构可增量构建。更换架构时，先保存旧构建目录和 wheel，或显式指定 `TORCH_BUILD_DIR` / `TORCH_WHEEL_DIR`；脚本不会自动删除或迁移它们。内存不足时降低 `MAX_JOBS`。`BUILD_TEST=1` 表示编译测试目标，不代表执行过全部 UT。

## 4. Build the Wheel (Container)

先保存已有 wheel 和重要日志。下面检查旧 cache 的架构，防止将 `sm80` 产物当作 `sm80a`；默认路径仍是原目录中的 `build/`、`dist/`。

```bash
python3 -I - <<'PY'
import os
from pathlib import Path
wheel_dir = Path(os.environ['TORCH_WHEEL_DIR'])
assert not list(wheel_dir.glob('torch-*.whl')), '请先保存已有 Torch wheel'
cache = Path(os.environ['TORCH_BUILD_DIR']) / 'CMakeCache.txt'
if cache.exists():
    entries = [line.split('=', 1)[1] for line in cache.read_text().splitlines()
               if line.startswith('TORCH_CUDA_ARCH_LIST:')]
    expected = set(os.environ['TORCH_CUDA_ARCH_LIST'].split(';'))
    assert entries and set(entries[0].split(';')) == expected, '请先保存旧 build 目录或显式指定 TORCH_BUILD_DIR'
PY
python3 -m tools.cudafy_compat --inplace
python3 -m pip wheel . -v --no-build-isolation --no-deps --no-cache-dir \
  -C "build-dir=$TORCH_BUILD_DIR" --wheel-dir "$TORCH_WHEEL_DIR" 2>&1 | tee compile.log
```

Success output: `Successfully built torch`.
默认 wheel：`pytorch/dist/torch-2.14.1-cp312-cp312-linux_x86_64.whl`；日志：`pytorch/compile.log`。

### 脚本入口（宿主机，可代替第 3–5 节）
先完成源码装配；未构建时选择手工步骤或脚本入口之一。脚本使用相同的依赖、构建开关和原目录，并安装 wheel、校验架构、执行 CPU 与 GPU 冒烟测试。

```bash
# Reuse the running container from Section 2 with the original repository mounted.
CONTAINER_NAME="$CONTAINER_NAME" bash "$COMPAT_ROOT/scripts/build.sh"

# Alternatively, start a temporary build container from the SDK image; do not also set CONTAINER_NAME.
# DOCKER_IMAGE="$SDK_IMAGE" bash "$COMPAT_ROOT/scripts/build.sh"
```

脚本默认：`TORCH_CUDA_ARCH_LIST="8.0a;8.9"`、`BUILD_TEST=1`、`MAX_JOBS=128`，产物留在原仓库。
`PYTORCH_DIR` 可显式覆盖宿主机源码位置；复用不同路径的容器时另设 `CONTAINER_PYTORCH_DIR`，并确保源码和 Git 对象均已挂载。
`CUDA_VISIBLE_DEVICES` 默认 `0`，应选择匹配架构的空闲卡。没有可用设备时可显式设置 `RUN_GPU_TESTS=0`，此时输出 GPU 验证未完成。
所有检查失败均返回非零；仅执行冒烟测试，不修改上游测试文件，不把跳过的 GPU 验证或未执行的全量 UT 报为通过。

After conversion, do not run `tools.sailify` or update/reset submodules. If conversion fails or its inputs change, start from a fresh checkout; do not delete the conversion receipt or use `--force`. A build-only failure can be retried after fixing the environment.

## 5. Install and Verify (Container)

```bash
cd "$COMPAT_ROOT/pytorch"
unset PYTHONPATH
python3 -m pip install --force-reinstall --no-deps \
  "$TORCH_WHEEL_DIR/torch-2.14.1-cp312-cp312-linux_x86_64.whl"
python3 -m pip check

python3 -I - <<'PY'
import os
import torch
print(torch.__version__, torch.version.cuda, torch.__file__)
assert torch.__version__ == "2.14.1"
assert torch.version.cuda == "13.0" and torch.cuda._is_compiled()
expected = {'sm_' + arch.replace('.', '') for arch in os.environ['TORCH_CUDA_ARCH_LIST'].split(';')}
actual = set(torch.cuda.get_arch_list())
print('编译架构:', sorted(actual))
assert actual == expected, (actual, expected)
a = torch.arange(16, dtype=torch.float32).reshape(4, 4).requires_grad_()
(a @ a.T).sum().backward()
assert torch.isfinite(a.grad).all()
print("installed wheel import / arch / CPU: OK")
PY
```

Check device usage first:

```bash
ppu-smi
```

Replace `CUDA_VISIBLE_DEVICES=0` with the physical index of an idle card.

测试卡必须匹配 wheel 的目标架构：仅 `8.0a` 的 wheel 应在 810 / 810E 上验收；M890 / M890P 是 `8.9`，不能用它的测试结果替代 sm80a 硬件验收。无匹配设备时仍可进行上面的安装与导入检查，但应明确标记 GPU 验证未完成。

```bash
CUDA_VISIBLE_DEVICES=0 timeout -k 10s 180s python3 -I - <<'PY'
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

assert torch.cuda.is_available()
a = torch.randn(64, 64, device="cuda")
assert torch.isfinite(a @ a.T).all()
q, k, v = [torch.randn(1, 8, 128, 64, device="cuda",
                      dtype=torch.bfloat16, requires_grad=True) for _ in range(3)]
with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
    out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
out.sum().backward()
torch.cuda.synchronize()
assert torch.isfinite(out).all()
assert all(x.grad is not None and torch.isfinite(x.grad).all() for x in (q, k, v))
print("matmul / Flash forward / backward: OK")
PY
```

The smoke test passes when it prints `matmul / Flash forward / backward: OK`.

## Re-enter the Container

```bash
docker exec -it "$CONTAINER_NAME" bash
```

在新的宿主机 Bash 会话中，先设置 `CONTAINER_NAME` 为实际容器名。If the container is stopped, run `docker start "$CONTAINER_NAME"` first. After entering it, run **3.3**.

## License

This repository uses the BSD 3-Clause License; see [LICENSE](LICENSE) and [NOTICE](NOTICE). Copyright for new compatibility code and modifications is held by Zhejiang Runhe Cloud Intelligence Technology Co., Ltd. Patches derived from public [PyTorch-for-SAIL](https://github.com/t-head/pytorch-for-sail) retain upstream copyright and license notices.
