# 可选的 Python AOT 构建

Nuitka **accelerated** 把白名单内的项目代码在构建时编译、链接成一个本机可执行文件。原有 `python -m …` 和脚本不变，也不需要装编译器才能照常使用。本配置不是 standalone：仍使用本机 CPython、标准库、NumPy 及各入口原有的可选依赖，不打包权重、数据、解释器或第三方库。

## 复现（从仓库根目录运行）

已验证环境见 [RESULTS.md](RESULTS.md)。需要可动态链接的 CPython 3.12、已有 `pip`、`setuptools`、`wheel`、NumPy 和可用的 Clang。构建依赖锁定为 PyPI 发布件的 SHA-256；其中 zstandard 的 wheel 针对 macOS arm64，其他平台需先核对对应发布件，不能直接沿用这个 wheel 哈希。

```sh
# 初次准备；.venv-aot 只用于本配置。已有同名目录时先核对，不要覆盖。
git check-ignore -q .venv-aot/bin/python && test ! -e .venv-aot &&
  mkdir -p .venv-aot/work/tmp .venv-aot/work/home &&
  TMPDIR="$PWD/.venv-aot/work/tmp" python3 -B -m venv \
    --without-pip --system-site-packages .venv-aot
env -i PATH=/usr/bin:/bin HOME="$PWD/.venv-aot/work/home" \
  TMPDIR="$PWD/.venv-aot/work/tmp" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PIP_CONFIG_FILE=/dev/null \
  .venv-aot/bin/python -Bm pip --disable-pip-version-check install \
    --index-url https://pypi.org/simple --no-input --no-cache-dir \
    --require-hashes --no-build-isolation --only-binary=ordered-set,zstandard \
    -r native_aot/requirements-build.txt

.venv-aot/bin/python -B native_aot/build.py --jobs 2
.venv-aot/bin/python -B native_aot/check_profile.py
```

只有上面显式的依赖安装步骤需要访问 PyPI；离线可改用受信任的本地包目录 `--no-index --find-links …`。构建过程不安装工具，不授权 Nuitka 自动下载；关闭 LTO/编译缓存，默认 2 个编译任务，可选 1–3 个。C 中间文件成功后自动移除。

## 用法与边界

```sh
repo="$PWD"
exe="$repo/.venv-aot/work/build/das-aot"
"$exe" --list                         # 只列出入口，不导入它们
"$exe" --probe                        # 只导入离线模块，检查运行时原生标记
(cd .venv-aot/work && TMPDIR="$PWD/tmp" "$exe" -m das_agi.order_audit)
(cd .venv-aot/work && TMPDIR="$PWD/tmp" "$exe" run_local_agi.py --help)
```

- [`aot_inventory.py`](aot_inventory.py) 明列 `das_agi`、`hyperworld` 的第一方模块及仓库顶层脚本；新模块不会自动加入。测试、工具链、第三方 H2Q 源码不计入第一方统计。H2Q 包装器本身在白名单内，其原有外部依赖仍须可导入。
- CLI 入口只接受名单中的名字；`-m` 不是通用 Python 执行器。构建插件只扩展原有 `__main__` 条件，保留其函数、顶层语句、参数和退出码；目标模块仍以自身限定名导入，而不是重命名为 `__main__`。依赖入口身份的反射、子进程重启等用法没有通用等价保证。
- 使用原始 `__file__` 以保留原入口相对数据路径。保留原仓库及对应 Python 环境；移动仓库、改变解释器或更新源码后重建。使用哪种模式都不会改变入口本来的文件写入或联网行为；不要把 `--list` 当作可以批量执行的安全任务列表。
- `check_profile.py` 只运行固定的离线测试，在独立工作目录中使用临时 HOME/TMPDIR，不启动模型、训练或自主会话。报告 XML、二进制、原始输出及测时样本均在已忽略的 `.venv-aot/work/` 内。无需时移除专用 `.venv-aot/` 即可，不影响默认环境。
