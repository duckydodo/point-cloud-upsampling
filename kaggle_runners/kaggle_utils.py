"""Shared utilities and environment setup for Kaggle batch runners.

Designed for Kaggle headless execution:
- Ephemeral /tmp/workspace scratch (fast, high IOPS, large capacity)
- Output artifacts saved to /kaggle/working/
- Automatic detection of /kaggle/input datasets
- Multi-GPU pinning and CUDA wheel installation helpers
- Time-guard monitoring to exit cleanly before session timeouts
"""
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

# Identify if running in Kaggle environment
IS_KAGGLE = Path("/kaggle").is_dir()

# Default directory structure
KAGGLE_WORKING = Path("/kaggle/working") if IS_KAGGLE else Path.cwd() / "kaggle_output"
KAGGLE_INPUT = Path("/kaggle/input") if IS_KAGGLE else Path.cwd() / "kaggle_input"
SCRATCH_ROOT = Path("/tmp/workspace") if IS_KAGGLE else Path.cwd() / "workspace"

# Configure PCSEG environment variables before importing pcseg modules
os.environ["PCSEG_ROOT"] = str(SCRATCH_ROOT)
os.environ["PCSEG_DATA"] = str(SCRATCH_ROOT / "data")
os.environ["POINTCEPT_DIR"] = str(SCRATCH_ROOT / "Pointcept")

# Ensure repository root is on sys.path
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pcseg import settings
settings.refresh_paths()


class TimeGuard:
    """Monitors elapsed time and alerts when near the execution limit (e.g., 11.5 hours on Kaggle)."""

    def __init__(self, max_hours=11.5):
        self.start_time = time.time()
        self.max_seconds = max_hours * 3600

    @property
    def elapsed_seconds(self):
        return time.time() - self.start_time

    @property
    def elapsed_hours(self):
        return self.elapsed_seconds / 3600

    @property
    def remaining_seconds(self):
        return max(0.0, self.max_seconds - self.elapsed_seconds)

    def should_stop(self, buffer_seconds=600):
        """Returns True if remaining time is less than buffer_seconds (default 10 minutes)."""
        return self.remaining_seconds < buffer_seconds

    def status(self):
        return (f"Elapsed: {self.elapsed_hours:.2f}h / "
                f"Limit: {self.max_seconds/3600:.1f}h "
                f"(Remaining: {self.remaining_seconds/60:.1f}m)")


def _test_cuda_spconv(python_exe=None, require_cuda=False):
    """Runs a minimal SubMConv3d forward pass in CUDA in a subprocess and prints diagnostics on failure."""
    py = str(python_exe or sys.executable)
    req_line = (
        'assert torch.cuda.is_available(), "torch.cuda.is_available() returned False"\n'
        if require_cuda
        else 'if not torch.cuda.is_available():\n    sys.exit(0)\n'
    )
    test_code = f"""
import sys, torch
{req_line}import spconv.pytorch as spconv
print(f"Checking spconv with python={{sys.version.split()[0]}} torch={{torch.__version__}} cuda={{torch.version.cuda}}")
coords = torch.unique(torch.randint(0, 20, (200, 3), device="cuda", dtype=torch.int32), dim=0)
idx = torch.cat([torch.zeros(len(coords), 1, dtype=torch.int32, device="cuda"), coords], 1)
x = spconv.SparseConvTensor(torch.randn(len(coords), 8, device="cuda"), idx, spatial_shape=[20, 20, 20], batch_size=1)
y = spconv.SubMConv3d(8, 16, 3, indice_key="t").cuda()(x)
assert y.features.shape == (len(coords), 16)
print("spconv SubMConv3d CUDA forward pass OK")
sys.exit(0)
"""
    r = subprocess.run([py, "-c", test_code], capture_output=True, text=True)
    if r.returncode != 0:
        print(f"[spconv CUDA check FAILED] interpreter={py} exit_code={r.returncode}")
        if r.stdout.strip():
            print(f"--- spconv check stdout ---\n{r.stdout.strip()}")
        if r.stderr.strip():
            print(f"--- spconv check stderr ---\n{r.stderr.strip()}")
        return False
    return True


def _uninstall_spconv(python_exe=None):
    """Uninstalls any existing spconv or cumm packages before trying the next candidate."""
    py = str(python_exe or sys.executable)
    subprocess.run(
        [py, "-m", "pip", "uninstall", "-y", "-q", "spconv", "spconv-cu124", "spconv-cu126", "spconv-cu130", "cumm", "cumm-cu130"],
        check=False,
    )


def _run_checked_cmd(cmd, label):
    """Runs a command capturing output; prints stdout/stderr verbosely if it fails."""
    print(f"[{label}] Running: {' '.join(str(c) for c in cmd)}")
    r = subprocess.run([str(c) for c in cmd], capture_output=True, text=True, check=False)
    if r.returncode != 0:
        print(f"[{label} FAILED] exit_code={r.returncode}")
        if r.stdout.strip():
            print(f"--- {label} stdout ---\n{r.stdout.strip()[-3000:]}")
        if r.stderr.strip():
            print(f"--- {label} stderr ---\n{r.stderr.strip()[-3000:]}")
    return r


def _is_valid_conda_manager(bin_path):
    """Validates that bin_path is a conda/mamba/micromamba CLI (rejects unrelated tools like BDD mamba)."""
    if not bin_path or not Path(bin_path).exists():
        return False
    try:
        r_ver = subprocess.run([str(bin_path), "--version"], capture_output=True, text=True, check=False, timeout=15)
        r_help = subprocess.run([str(bin_path), "create", "--help"], capture_output=True, text=True, check=False, timeout=15)
    except Exception:
        return False
    if r_ver.returncode != 0 or r_help.returncode != 0:
        return False
    combined_ver = f"{r_ver.stdout}\n{r_ver.stderr}".lower()
    combined_help = f"{r_help.stdout}\n{r_help.stderr}".lower()
    # Genuine conda / conda-forge mamba / micromamba prints conda metadata and supports create --prefix
    is_conda = ("conda" in combined_ver) or ("conda" in combined_help) or ("micromamba" in Path(bin_path).name.lower())
    return is_conda and ("prefix" in combined_help or "-p " in combined_help)


def _resolve_uv_cmd(allow_install=True):
    """Finds `uv` (or installs it with pip if missing) and returns the command prefix list, or None."""
    uv_candidates = [
        shutil.which("uv"),
        str(Path.home() / ".local" / "bin" / "uv"),
        str(Path(sys.executable).parent / "uv"),
        "/usr/local/bin/uv",
    ]
    for cand in uv_candidates:
        if cand and Path(cand).is_file():
            r = subprocess.run([cand, "--version"], capture_output=True, text=True, check=False)
            if r.returncode == 0:
                return [cand]

    r_mod = subprocess.run([sys.executable, "-m", "uv", "--version"], capture_output=True, text=True, check=False)
    if r_mod.returncode == 0:
        return [sys.executable, "-m", "uv"]

    if allow_install:
        print("`uv` not found; installing `uv` via pip...")
        res = _run_checked_cmd([sys.executable, "-m", "pip", "install", "-q", "uv"], "install uv")
        if res.returncode == 0:
            for cand in uv_candidates:
                if cand and Path(cand).is_file():
                    r = subprocess.run([cand, "--version"], capture_output=True, text=True, check=False)
                    if r.returncode == 0:
                        return [cand]
            r_mod = subprocess.run([sys.executable, "-m", "uv", "--version"], capture_output=True, text=True, check=False)
            if r_mod.returncode == 0:
                return [sys.executable, "-m", "uv"]
    return None


def _find_env_manager(allow_install_uv=True):
    """Returns (kind, cmd_prefix) preferring `uv` first, then validated conda/micromamba/mamba fallbacks."""
    uv_cmd = _resolve_uv_cmd(allow_install=allow_install_uv)
    if uv_cmd:
        return "uv", uv_cmd

    conda_candidates = [
        ("conda", shutil.which("conda")),
        ("conda", "/opt/conda/bin/conda"),
        ("micromamba", shutil.which("micromamba")),
        ("micromamba", "/opt/conda/bin/micromamba"),
        ("mamba", shutil.which("mamba")),
        ("mamba", "/opt/conda/bin/mamba"),
    ]
    seen = set()
    for kind, path in conda_candidates:
        if not path or path in seen:
            continue
        seen.add(path)
        if _is_valid_conda_manager(path):
            return kind, [path]
    return None, None


def _provision_pt_env_py311(env_dir="/tmp/pt_env"):
    """Creates or updates an isolated Python 3.11 + PyTorch 2.5.1 cu124 + spconv-cu124 env for Pointcept."""
    env_path = Path(env_dir)
    pt_py = env_path / "bin" / "python"

    pt_deps = [
        "numpy<2",
        "spconv-cu124",
        "scipy",
        "tqdm",
        "pyyaml",
        "addict",
        "yapf",
        "timm",
        "termcolor",
        "einops",
        "tensorboard",
        "tensorboardX",
        "wandb",
        "h5py",
        "Pillow",
        "packaging",
        "regex",
        "plyfile",
        "torch-geometric",
        "scikit-learn",
    ]

    uv_cmd = _resolve_uv_cmd(allow_install=True)

    if pt_py.exists():
        print(f"Found existing isolated Pointcept environment at {env_path}; syncing deps & verifying CUDA spconv...")
        if uv_cmd:
            r_sync = _run_checked_cmd(
                [*uv_cmd, "pip", "install", "--python", str(pt_py), *pt_deps],
                "uv pip sync Pointcept deps (existing pt_env)",
            )
        else:
            r_sync = _run_checked_cmd(
                [str(pt_py), "-m", "pip", "install", "--no-cache-dir", "-q", *pt_deps],
                "pip sync Pointcept deps (existing pt_env)",
            )
        if r_sync.returncode == 0 and _test_cuda_spconv(pt_py, require_cuda=True):
            print(f"Reusing verified isolated Pointcept interpreter: {pt_py}")
            return str(pt_py)
        print(f"Existing {env_path} failed sync/verification; recreating cleanly...")
        shutil.rmtree(env_path, ignore_errors=True)

    # Build ordered manager attempts: uv first, then validated conda/micromamba/mamba fallbacks
    attempts = []
    if uv_cmd:
        attempts.append(("uv", uv_cmd))
    for kind, name in [("conda", "conda"), ("micromamba", "micromamba"), ("mamba", "mamba")]:
        for path in (shutil.which(name), f"/opt/conda/bin/{name}"):
            if path and _is_valid_conda_manager(path) and (kind, [path]) not in attempts:
                attempts.append((kind, [path]))

    if not attempts:
        raise RuntimeError(
            "Host spconv CUDA verification failed and none of uv, conda, micromamba, or validated mamba "
            "is available to provision an isolated Python 3.11 + spconv-cu124 environment at /tmp/pt_env."
        )

    last_error = None
    for mgr_kind, mgr_cmd in attempts:
        shutil.rmtree(env_path, ignore_errors=True)
        print(f"\nProvisioning isolated Python 3.11 Pointcept environment at {env_path} using {mgr_kind} ({' '.join(mgr_cmd)})...")
        if mgr_kind == "uv":
            r_env = _run_checked_cmd([*mgr_cmd, "venv", "--python", "3.11", str(env_path), "--seed"], "uv venv")
            if r_env.returncode != 0 or not pt_py.exists():
                last_error = f"uv venv failed (exit {r_env.returncode})"
                continue
            r_torch = _run_checked_cmd(
                [
                    *mgr_cmd, "pip", "install", "--python", str(pt_py),
                    "torch==2.5.1", "torchvision==0.20.1",
                    "--index-url", "https://download.pytorch.org/whl/cu124",
                ],
                "uv pip install torch cu124",
            )
            if r_torch.returncode != 0:
                last_error = f"uv pip install torch cu124 failed (exit {r_torch.returncode})"
                continue
            r_deps = _run_checked_cmd(
                [*mgr_cmd, "pip", "install", "--python", str(pt_py), *pt_deps],
                "uv pip install spconv-cu124 & Pointcept deps",
            )
            if r_deps.returncode != 0:
                last_error = f"uv pip install spconv-cu124/deps failed (exit {r_deps.returncode})"
                continue
        else:
            r_env = _run_checked_cmd([*mgr_cmd, "create", "-y", "-p", str(env_path), "python=3.11", "pip"], f"{mgr_kind} create")
            if r_env.returncode != 0 or not pt_py.exists():
                last_error = f"{mgr_kind} create failed (exit {r_env.returncode})"
                continue
            r_torch = _run_checked_cmd(
                [
                    str(pt_py), "-m", "pip", "install", "--no-cache-dir", "-q",
                    "torch==2.5.1", "torchvision==0.20.1",
                    "--index-url", "https://download.pytorch.org/whl/cu124",
                ],
                "pt_env install torch cu124",
            )
            if r_torch.returncode != 0:
                last_error = f"pip install torch cu124 failed (exit {r_torch.returncode})"
                continue
            r_deps = _run_checked_cmd(
                [str(pt_py), "-m", "pip", "install", "--no-cache-dir", "-q", *pt_deps],
                "pt_env install spconv-cu124 & Pointcept deps",
            )
            if r_deps.returncode != 0:
                last_error = f"pip install spconv-cu124/deps failed (exit {r_deps.returncode})"
                continue

        if _test_cuda_spconv(pt_py, require_cuda=True):
            print(f"SUCCESS: Isolated Pointcept interpreter verified on CUDA: {pt_py}")
            return str(pt_py)
        last_error = f"spconv SubMConv3d CUDA verification failed inside {pt_py}"

    raise RuntimeError(
        f"Failed to provision a CUDA-verified Python 3.11 Pointcept environment at {env_path}: {last_error}"
    )


def setup_kaggle_env(install_spconv=True, setup_pointcept=False):
    """Detects CUDA version, installs verified spconv (or Python 3.11 /tmp/pt_env fallback), and prepares Pointcept."""
    print("=" * 70)
    print("Initializing Kaggle Environment...")
    print(f"IS_KAGGLE: {IS_KAGGLE}")
    print(f"Python: {sys.version.split()[0]} | Executable: {sys.executable}")

    # Default Pointcept interpreter to current sys.executable unless overridden by /tmp/pt_env fallback
    os.environ.setdefault("PCSEG_POINTCEPT_PYTHON", sys.executable)
    # Disable W&B online prompts/logging in headless Kaggle batch runs
    os.environ["WANDB_MODE"] = "disabled"
    os.environ["WANDB_SILENT"] = "true"

    # Ensure scratch directories exist
    settings.ensure_dirs()
    print(f"Scratch PCSEG_ROOT: {settings.ROOT}")
    print(f"Scratch PCSEG_DATA: {settings.DATA}")

    # Check CUDA and GPU
    g = settings.gpu_info()
    has_cuda = False
    if g:
        print(f"Detected GPU 0: {g[0]} ({g[1]:.1f} GB VRAM, CC {g[2]})")
        has_cuda = True
    else:
        print("No GPU detected by PyTorch yet.")

    # Pin CUDA_VISIBLE_DEVICES if multiple GPUs present unless user specifies
    if "CUDA_VISIBLE_DEVICES" not in os.environ and g:
        try:
            import torch
            num_gpus = torch.cuda.device_count()
            print(f"Total visible GPUs: {num_gpus}")
            if num_gpus > 1:
                print("Setting CUDA_VISIBLE_DEVICES=0 for stable single-process Pointcept runs.")
                os.environ["CUDA_VISIBLE_DEVICES"] = "0"
        except Exception:
            pass

    # CUDA-verified spconv installation (Stages 2 & 3 only)
    if install_spconv and has_cuda:
        print("\nChecking spconv CUDA compatibility...")
        if _test_cuda_spconv(sys.executable, require_cuda=True):
            print("Host spconv is already installed and verified on CUDA!")
            os.environ["PCSEG_POINTCEPT_PYTHON"] = sys.executable
        elif sys.version_info >= (3, 13):
            print(
                f"Python {sys.version_info.major}.{sys.version_info.minor} lacks prebuilt spconv CUDA wheels; "
                "skipping host spconv installs and provisioning isolated Python 3.11 (/tmp/pt_env)..."
            )
            pt_py = _provision_pt_env_py311("/tmp/pt_env")
            os.environ["PCSEG_POINTCEPT_PYTHON"] = pt_py
        else:
            print("Host spconv not importable or CUDA test failed. Trying host wheels...")
            candidates = [
                # 1. spconv-cu126 (bundles CUDA 12.6 runtime, supports Python 3.9-3.12, natively supports T4 sm_75)
                (["pip", "install", "-q", "spconv-cu126"], "spconv-cu126"),
                # 2. CUDA 13.0 fallback from ratharog
                (["pip", "install", "-q", "cumm-cu130", "spconv-cu130", "--extra-index-url", "https://ratharog.github.io/cumm-spconv/"], "spconv-cu130"),
            ]
            installed_ok = False
            for cmd, name in candidates:
                print(f"Attempting host installation: {name}...")
                _uninstall_spconv(sys.executable)
                res = _run_checked_cmd([sys.executable, "-m"] + cmd, f"host {name}")
                if res.returncode == 0 and _test_cuda_spconv(sys.executable, require_cuda=True):
                    print(f"SUCCESS: Host {name} installed and verified on CUDA SubMConv3d forward pass!")
                    os.environ["PCSEG_POINTCEPT_PYTHON"] = sys.executable
                    installed_ok = True
                    break
                else:
                    print(f"FAILED: Host {name} did not pass CUDA verification.")

            if not installed_ok:
                _uninstall_spconv(sys.executable)
                print("\nHost spconv wheels failed on this runtime; falling back to isolated Python 3.11 (/tmp/pt_env)...")
                pt_py = _provision_pt_env_py311("/tmp/pt_env")
                os.environ["PCSEG_POINTCEPT_PYTHON"] = pt_py

    # Keep pcseg.env_setup.PY synchronized with selected Pointcept interpreter
    from pcseg import env_setup
    env_setup.PY = os.environ["PCSEG_POINTCEPT_PYTHON"]
    print(f"Pointcept interpreter (PCSEG_POINTCEPT_PYTHON): {env_setup.PY}")

    # Pointcept preparation & import verification
    if setup_pointcept:
        print("\nPreparing Pointcept at pinned commit 1342eda with shims and patches...")
        env_setup.prepare_pointcept()
        print("\nVerifying Pointcept module imports inside Pointcept interpreter...")
        env_setup.import_test()

    print("=" * 70)


def copy_directory(src, dst, max_size_gb=15.0):
    """Safely copies files from src to dst, verifying destination does not exceed max_size_gb."""
    src = Path(src)
    dst = Path(dst)
    if not src.exists():
        raise FileNotFoundError(f"Source directory {src} does not exist.")

    dst.mkdir(parents=True, exist_ok=True)
    total_copied = 0
    for root, _, files in os.walk(src):
        rel_path = Path(root).relative_to(src)
        target_dir = dst / rel_path
        target_dir.mkdir(parents=True, exist_ok=True)
        for f in files:
            source_file = Path(root) / f
            dest_file = target_dir / f
            shutil.copy2(source_file, dest_file)
            total_copied += dest_file.stat().st_size

    total_gb = total_copied / (1024 ** 3)
    print(f"Copied {src} -> {dst} ({total_gb:.2f} GB)")
    if total_gb > max_size_gb:
        print(f"WARNING: Output size ({total_gb:.2f} GB) exceeds safe threshold ({max_size_gb} GB)!")
    return total_gb


def find_input_dataset(dataset_name_keywords, max_depth=4):
    """Recursively scans /kaggle/input up to max_depth for directories matching keywords in priority order."""
    if not KAGGLE_INPUT.exists():
        return None
    dirs = []

    def _walk(p, depth):
        if depth > max_depth or not p.is_dir():
            return
        for item in sorted(p.iterdir()):
            if item.is_dir():
                dirs.append(item)
                if not item.name.startswith("Area_"):
                    _walk(item, depth + 1)

    _walk(KAGGLE_INPUT, 0)
    for kw in dataset_name_keywords:
        kw_l = kw.lower()
        for d in dirs:
            if kw_l in d.name.lower():
                return d
    return None


def get_directory_size_mb(path):
    """Calculates total size of all files under path in megabytes."""
    p = Path(path)
    if not p.exists():
        return 0.0
    total = sum(f.stat().st_size for f in p.rglob("*") if f.is_file())
    return total / (1024 * 1024)


def log_disk_usage(output_dir, max_safe_gb=15.0):
    """Logs current disk usage of output_dir against the safe threshold."""
    size_mb = get_directory_size_mb(output_dir)
    size_gb = size_mb / 1024.0
    print(f"\n--- Disk Usage Check: {output_dir} ---")
    print(f"Total size: {size_mb:.2f} MB ({size_gb:.3f} GB) / Safe Cap: {max_safe_gb:.1f} GB")
    if size_gb > max_safe_gb:
        print(f"WARNING: Output directory ({size_gb:.2f} GB) exceeds safe threshold ({max_safe_gb} GB)!")
    else:
        print(f"Disk headroom remaining: {max_safe_gb - size_gb:.2f} GB OK.")
    return size_gb


def list_kaggle_inputs(root=None, max_depth=4):
    """Returns a readable multi-line summary of files and folders under /kaggle/input up to max_depth."""
    base = Path(root) if root else KAGGLE_INPUT
    if not base.exists():
        return f"Input directory {base} does not exist."
    lines = [f"{base}:"]

    def _walk(d, depth):
        if depth > max_depth:
            return
        indent = "  " * depth
        try:
            entries = sorted(d.iterdir())
        except OSError as exc:
            lines.append(f"{indent}[unreadable: {exc}]")
            return
        for item in entries[:15]:
            if item.is_dir():
                lines.append(f"{indent}[dir]  {item.name}/")
                # Stop descending into S3DIS room trees to keep listing compact
                if not item.name.startswith("Area_") and depth < max_depth:
                    _walk(item, depth + 1)
            else:
                lines.append(f"{indent}[file] {item.name} ({item.stat().st_size / (1024**2):.2f} MB)")
        if len(entries) > 15:
            lines.append(f"{indent}... ({len(entries) - 15} more items)")

    _walk(base, 1)
    return "\n".join(lines)


def locate_stage1_artifacts(stage1_input_dir=None, smoke_test=False):
    """Recursively locates Stage 1 upsampler checkpoints and split indices.

    Searches stage1_input_dir and /kaggle/input recursively regardless of folder nesting.
    Imports models into settings.UPSAMPLER and returns (stage1_dir, split_indices_path).
    Fails fast with actionable input diagnostic if required artifacts are missing in non-smoke runs.
    """
    settings.refresh_paths()
    search_roots = []
    if stage1_input_dir and Path(stage1_input_dir).exists():
        search_roots.append(Path(stage1_input_dir))
    elif KAGGLE_INPUT.exists():
        for item in KAGGLE_INPUT.iterdir():
            if item.is_dir():
                search_roots.append(item)

    found_upsamplers = False
    found_indices = None
    stage1_dir = None

    for root in search_roots:
        # Search for split_indices_sparse25.npz
        if not found_indices:
            for npz in root.rglob("split_indices_sparse25.npz"):
                found_indices = npz
                stage1_dir = root
                break

        # Search for best.pt or last.pt
        for ckpt in root.rglob("*.pt"):
            if ckpt.name in ("best.pt", "last.pt"):
                model_name = ckpt.parent.name
                if model_name in ("upsampler", "stage1_out", "stage1", "working", "kaggle_output"):
                    model_name = "full_x4"
                dst_m = settings.UPSAMPLER / model_name
                dst_m.mkdir(parents=True, exist_ok=True)
                shutil.copy2(ckpt, dst_m / ckpt.name)
                # Also copy log.json if adjacent
                if (ckpt.parent / "log.json").exists():
                    shutil.copy2(ckpt.parent / "log.json", dst_m / "log.json")
                found_upsamplers = True
                stage1_dir = root
                print(f"Imported Stage 1 upsampler checkpoint: {ckpt} -> {dst_m / ckpt.name}")

    # Fallback check: if full_x4 wasn't found but dev_x4 was, copy dev_x4 as full_x4
    full_ckpt = settings.UPSAMPLER / "full_x4" / "last.pt"
    if not full_ckpt.exists():
        dev_ckpt = settings.UPSAMPLER / "dev_x4" / "last.pt"
        if dev_ckpt.exists():
            print(f"full_x4 not found, duplicating dev_x4 as full_x4: {dev_ckpt}")
            (settings.UPSAMPLER / "full_x4").mkdir(parents=True, exist_ok=True)
            shutil.copy2(dev_ckpt, full_ckpt)
            if (settings.UPSAMPLER / "dev_x4" / "best.pt").exists():
                shutil.copy2(settings.UPSAMPLER / "dev_x4" / "best.pt", settings.UPSAMPLER / "full_x4" / "best.pt")
            found_upsamplers = True

    if not found_upsamplers and not smoke_test:
        listing = list_kaggle_inputs()
        raise RuntimeError(
            "ERROR: Stage 1 artifacts not found!\n"
            "Looked recursively for 'best.pt' and 'split_indices_sparse25.npz' under /kaggle/input.\n"
            "Please mount your Stage 1 notebook output as an Input Dataset in this Kaggle session.\n\n"
            f"Current /kaggle/input contents:\n{listing}"
        )

    if found_indices:
        print(f"Found Stage 1 sparse split indices: {found_indices}")
    elif not smoke_test:
        print("Notice: split_indices_sparse25.npz not found; will use deterministic seed formula.")

    return stage1_dir, found_indices


def locate_stage2_artifacts(stage2_input_dir=None, smoke_test=False):
    """Recursively locates Stage 2 baseline evaluations and checkpoints.

    Searches stage2_input_dir and /kaggle/input recursively regardless of folder nesting.
    Imports results into settings.RESULTS and models into settings.EXP.
    Fails fast with actionable input diagnostic if required artifacts are missing in non-smoke runs.
    """
    settings.refresh_paths()
    search_roots = []
    if stage2_input_dir and Path(stage2_input_dir).exists():
        search_roots.append(Path(stage2_input_dir))
    elif KAGGLE_INPUT.exists():
        for item in KAGGLE_INPUT.iterdir():
            if item.is_dir():
                search_roots.append(item)

    found_results = 0
    stage2_dir = None
    settings.RESULTS.mkdir(parents=True, exist_ok=True)

    for root in search_roots:
        # Search for evaluation JSON files
        for jf in root.rglob("*.json"):
            if "_on_" in jf.name or jf.name in ("stage2_summary.json", "A_dense_on_dense.json"):
                shutil.copy2(jf, settings.RESULTS / jf.name)
                found_results += 1
                stage2_dir = root
                print(f"Imported baseline evaluation metric: {jf.name}")

        # Search for exp model checkpoints (model_last.pth or model_best.pth)
        for ckpt in root.rglob("model_*.pth"):
            parts = ckpt.parts
            exp_name = None
            if "model" in parts:
                idx = parts.index("model")
                if idx > 0:
                    exp_name = parts[idx - 1]
            if exp_name:
                dst_exp = settings.EXP / exp_name / "model"
                dst_exp.mkdir(parents=True, exist_ok=True)
                shutil.copy2(ckpt, dst_exp / ckpt.name)
                # Copy adjacent config.py if present
                exp_src = ckpt.parent.parent
                if (exp_src / "config.py").exists():
                    shutil.copy2(exp_src / "config.py", settings.EXP / exp_name / "config.py")
                stage2_dir = root
                print(f"Imported baseline checkpoint: {exp_name}/{ckpt.name}")

    if found_results == 0 and not smoke_test:
        listing = list_kaggle_inputs()
        raise RuntimeError(
            "ERROR: Stage 2 artifacts not found!\n"
            "Looked recursively for baseline results (*_on_*.json) and checkpoints under /kaggle/input.\n"
            "Please mount your Stage 2 notebook output as an Input Dataset in this Kaggle session.\n\n"
            f"Current /kaggle/input contents:\n{listing}"
        )

    print(f"Located {found_results} Stage 2 evaluation metrics.")
    return stage2_dir


def checkpoint_mirror(name, output_dir):
    """Copies minimal, essential checkpoints and logs for experiment `name` to output_dir.

    Strictly excludes bulky intermediate epoch_*.pth checkpoints to stay well within
    the 19.5 GB /kaggle/working disk cap.
    """
    src = settings.EXP / name
    dst = Path(output_dir) / "exp" / name
    if not src.exists():
        return

    dst.mkdir(parents=True, exist_ok=True)

    # 1. Copy ONLY model_best.pth and model_last.pth from model/
    src_model = src / "model"
    if src_model.exists():
        dst_model = dst / "model"
        dst_model.mkdir(parents=True, exist_ok=True)
        for allowed in ("model_best.pth", "model_last.pth"):
            f = src_model / allowed
            if f.exists():
                shutil.copy2(f, dst_model / allowed)

    # 2. Copy configs, logs, and metadata files
    for meta_file in ["config.py", "train.log", "train_done.json", "stdout.txt"]:
        s = src / meta_file
        if s.exists():
            shutil.copy2(s, dst / meta_file)

    # 3. Copy test results summaries (seconds.txt, test log) without duplicating huge arrays
    for test_dir in src.glob("test_*"):
        if test_dir.is_dir():
            dst_test = dst / test_dir.name
            dst_test.mkdir(parents=True, exist_ok=True)
            for f in test_dir.glob("*.txt"):
                shutil.copy2(f, dst_test / f.name)
            for f in test_dir.glob("*.log"):
                shutil.copy2(f, dst_test / f.name)

    usage_mb = get_directory_size_mb(output_dir)
    print(f"[Checkpoint-Mirror] Mirrored {name} -> {dst} | Output usage: {usage_mb:.2f} MB")


def _validate_s3dis_dense(dense_dir, smoke_test=False):
    """Validates S3DIS dense structure and verifies Area_5/office_19 integrity."""
    dense_path = Path(dense_dir)
    if not dense_path.is_dir():
        raise FileNotFoundError(f"Dense dataset directory not found: {dense_path}")

    areas = [f"Area_{i}" for i in range(1, 7)]
    if smoke_test:
        areas = [a for a in areas if (dense_path / a).is_dir()]
        if not areas:
            areas = [d.name for d in dense_path.iterdir() if d.is_dir() and d.name.startswith("Area_")]

    print(f"\n[Validation] Checking dense S3DIS at {dense_path}...")
    for a in areas:
        area_dir = dense_path / a
        if not area_dir.is_dir():
            if smoke_test:
                continue
            raise RuntimeError(f"Missing expected {a} in {dense_path}")
        rooms = [r for r in area_dir.iterdir() if r.is_dir()]
        if not rooms:
            raise RuntimeError(f"No room folders found under {area_dir}")
        print(f"  {a}: {len(rooms)} rooms found.")

    # Specific check for Area_5/office_19 (largest room, prone to OOM/corruption)
    off19_dir = dense_path / "Area_5" / "office_19"
    if off19_dir.is_dir():
        print("  Verifying Area_5/office_19 integrity...")
        for req in ["coord.npy", "color.npy", "segment.npy"]:
            f = off19_dir / req
            if not f.exists():
                raise RuntimeError(f"Area_5/office_19 missing required file: {req}")

        import numpy as np
        coord = np.load(off19_dir / "coord.npy")
        color = np.load(off19_dir / "color.npy")
        segment = np.load(off19_dir / "segment.npy")

        if coord.shape[0] != color.shape[0] or coord.shape[0] != segment.shape[0]:
            raise ValueError(
                f"Area_5/office_19 length mismatch: coord={coord.shape[0]}, "
                f"color={color.shape[0]}, segment={segment.shape[0]}"
            )
        if coord.ndim != 2 or coord.shape[1] != 3:
            raise ValueError(f"Area_5/office_19 invalid coord shape: {coord.shape}")
        if color.ndim != 2 or color.shape[1] != 3:
            raise ValueError(f"Area_5/office_19 invalid color shape: {color.shape}")
        if not (np.isfinite(coord[:1000]).all() and np.isfinite(color[:1000]).all()):
            raise ValueError("Area_5/office_19 contains non-finite values in coord or color sample.")
        print(f"  Area_5/office_19 integrity OK: {len(coord):,} points, valid coord/color/segment.")
    else:
        if not smoke_test:
            print("  Notice: Area_5/office_19 not present for individual inspection.")


_TAR_SUFFIXES = (".tar", ".tar.gz", ".tgz", ".tar.xz")


def _load_synth_module():
    """Loads REPO_ROOT/tests/synth.py directly by file path to prevent shadowing by global 'tests' packages."""
    import importlib.util

    synth_path = REPO_ROOT / "tests" / "synth.py"
    if not synth_path.exists():
        raise FileNotFoundError(f"Synthetic dataset generator not found at {synth_path}")
    spec = importlib.util.spec_from_file_location("_pcseg_tests_synth", str(synth_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not create module spec for {synth_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _has_area_dirs(directory):
    """Returns True if directory directly contains Area_1 or any Area_* folder."""
    d = Path(directory)
    if not d.is_dir():
        return False
    if (d / "Area_1").is_dir():
        return True
    try:
        return any(child.is_dir() and child.name.startswith("Area_") for child in d.iterdir())
    except OSError:
        return False


def _find_tar_files(directory):
    """Returns sorted tar archive paths directly inside directory."""
    d = Path(directory)
    if d.is_file() and d.name.endswith(_TAR_SUFFIXES):
        return [d]
    if not d.is_dir():
        return []
    try:
        return sorted(p for p in d.iterdir() if p.is_file() and p.name.endswith(_TAR_SUFFIXES))
    except OSError:
        return []


def _discover_s3dis_candidates(search_root, max_depth=5):
    """Recursively walks search_root up to max_depth, stopping once Area_1..Area_6 or *.tar is found."""
    root = Path(search_root)
    if not root.exists():
        return []
    if root.is_file():
        return [root] if root.name.endswith(_TAR_SUFFIXES) else []

    found = []
    seen = set()

    def _walk(d, depth):
        try:
            resolved = d.resolve()
        except OSError:
            resolved = d
        if resolved in seen:
            return
        seen.add(resolved)

        # Case (a): d/s3dis contains Area_*
        if _has_area_dirs(d / "s3dis"):
            found.append(d)
            return

        # Case (b): d directly contains Area_*
        if _has_area_dirs(d):
            found.append(d)
            return

        # Case (c): d directly contains a *.tar* archive
        if _find_tar_files(d):
            found.append(d)
            return

        if depth >= max_depth:
            return

        try:
            subdirs = sorted(p for p in d.iterdir() if p.is_dir() and not p.name.startswith("."))
        except OSError:
            return
        for sub in subdirs:
            _walk(sub, depth + 1)

    _walk(root, 0)

    kw_priority = ["s3dis-dense", "s3dis", "stanford", "point-cloud", "pcseg-data", "data"]

    def _rank(path):
        joined = "/".join(part.lower() for part in path.parts)
        kw_score = len(kw_priority)
        for i, kw in enumerate(kw_priority):
            if kw in joined:
                kw_score = i
                break
        is_dir_layout = 0 if (_has_area_dirs(path / "s3dis") or _has_area_dirs(path)) else 1
        return (kw_score, is_dir_layout, len(path.parts), str(path))

    found.sort(key=_rank)
    return found


def prepare_s3dis_from_kaggle_input(smoke_test=False, custom_data_root=None):
    """Locates and prepares S3DIS dense dataset under settings.DENSE (/tmp/workspace/data/s3dis).

    Recursively discovers Kaggle mounts such as /kaggle/input/datasets/<user>/s3dis-dense/ (up to depth 5).
    Supports three mount structures:
    (a) Directory containing s3dis/Area_1..Area_6 (symlink or copy)
    (b) Directory containing Area_1..Area_6 directly at root (symlink or copy)
    (c) Archive containing s3dis_dense.tar or *.tar* (extract and normalize)

    When smoke_test=False, raises FileNotFoundError if no valid S3DIS dataset is found.
    """
    target_dense = settings.DENSE
    settings.DATA.mkdir(parents=True, exist_ok=True)

    if smoke_test:
        print("[Smoke-Test] Generating synthetic S3DIS dataset (1 room per area, 2,000 points)...")
        synth = _load_synth_module()
        synth.make_dataset(settings.DATA, rooms_per_area=1, n=2000, seed=0)
        _validate_s3dis_dense(target_dense, smoke_test=True)
        return target_dense

    # Clean up broken symlink if present
    if target_dense.is_symlink() and not target_dense.exists():
        print(f"Cleaning up broken symlink at {target_dense}")
        target_dense.unlink()

    # Check if target_dense is already populated and valid
    if target_dense.is_dir() and (target_dense / "Area_1").is_dir():
        print(f"S3DIS dense dataset already present at {target_dense}")
        _validate_s3dis_dense(target_dense, smoke_test=False)
        return target_dense

    # Identify candidate search locations recursively (up to depth 5)
    if custom_data_root is not None:
        search_base = Path(custom_data_root)
        candidates = _discover_s3dis_candidates(search_base, max_depth=5)
    elif KAGGLE_INPUT.exists():
        search_base = KAGGLE_INPUT
        candidates = _discover_s3dis_candidates(KAGGLE_INPUT, max_depth=5)
    else:
        search_base = KAGGLE_INPUT
        candidates = []

    print(f"Candidate dataset locations: {[str(c) for c in candidates]}")

    prepared = False
    for cand in candidates:
        # Case (a): cand / "s3dis" exists and contains Area_*
        if _has_area_dirs(cand / "s3dis"):
            src_dense = cand / "s3dis"
            print(f"Found Case (a) layout at {src_dense}. Linking to {target_dense}...")
            if target_dense.is_symlink():
                target_dense.unlink()
            try:
                os.symlink(src_dense.resolve(), target_dense)
                print(f"Created symlink: {target_dense} -> {src_dense.resolve()}")
            except OSError:
                copy_directory(src_dense, target_dense)
            prepared = True
            break

        # Case (b): cand contains Area_* directly at root
        if _has_area_dirs(cand):
            print(f"Found Case (b) layout at {cand}. Linking to {target_dense}...")
            if target_dense.is_symlink():
                target_dense.unlink()
            try:
                os.symlink(cand.resolve(), target_dense)
                print(f"Created symlink: {target_dense} -> {cand.resolve()}")
            except OSError:
                copy_directory(cand, target_dense)
            prepared = True
            break

        # Case (c): cand is or contains a tar archive
        tar_files = _find_tar_files(cand)
        if tar_files:
            # Prioritize dense archive
            tar_files.sort(key=lambda p: (0 if "dense" in p.name.lower() else (1 if "s3dis" in p.name.lower() else 2), p.name))
            chosen_tar = tar_files[0]
            print(f"Found Case (c) archive {chosen_tar}. Extracting into {settings.DATA}...")
            subprocess.run(["tar", "-xf", str(chosen_tar), "-C", str(settings.DATA)], check=True)
            print(f"Extraction of {chosen_tar.name} complete. Normalizing layout...")

            # Normalize extracted structure
            if (target_dense / "Area_1").is_dir():
                print(f"Layout already normalized at {target_dense}")
            elif (settings.DATA / "Area_1").is_dir():
                print(f"Moving extracted Area_* into {target_dense}...")
                target_dense.mkdir(parents=True, exist_ok=True)
                for area_dir in settings.DATA.glob("Area_*"):
                    if area_dir.is_dir() and area_dir != target_dense:
                        shutil.move(str(area_dir), str(target_dense / area_dir.name))
            else:
                # Search for nested Area_1
                nested_area = None
                for p in settings.DATA.rglob("Area_1"):
                    if p.is_dir() and p.parent != target_dense:
                        nested_area = p.parent
                        break
                if nested_area:
                    print(f"Found nested directory {nested_area}. Moving into {target_dense}...")
                    target_dense.mkdir(parents=True, exist_ok=True)
                    for area_dir in nested_area.glob("Area_*"):
                        if area_dir.is_dir():
                            shutil.move(str(area_dir), str(target_dense / area_dir.name))

            prepared = True
            break

    if not prepared or not target_dense.exists() or not (target_dense / "Area_1").is_dir():
        listing = list_kaggle_inputs(root=search_base, max_depth=4)
        raise FileNotFoundError(
            "ERROR: Complete S3DIS dense dataset (Area_1..Area_6 or *.tar) not found!\n"
            f"Searched recursively (up to depth 5) under: {search_base}\n"
            "Attach a valid S3DIS Kaggle input dataset (e.g. /kaggle/input/datasets/<user>/s3dis-dense/) "
            "or pass --data-root.\n\n"
            f"Directory listing (up to depth 4):\n{listing}"
        )

    _validate_s3dis_dense(target_dense, smoke_test=False)
    return target_dense


def materialize_sparse25(
    dense_root=None,
    sparse_root=None,
    indices_file=None,
    export_indices_path=None,
    keep_ratio=0.25,
    seed=42,
    smoke_test=False,
):
    """Deterministically generates or restores s3dis_sparse25 from dense_root.

    If indices_file is provided (e.g. split_indices_sparse25.npz from Stage 1),
    subsamples using the exact stored indices. Otherwise, computes deterministic
    per-room seeds using a SHA-256 room key hash.

    Optionally exports split_indices_sparse25.npz and split_metadata.json.
    """
    import hashlib
    import json
    import numpy as np

    dense_path = Path(dense_root or settings.DENSE)
    sparse_path = Path(sparse_root or settings.SP25)
    sparse_path.mkdir(parents=True, exist_ok=True)

    loaded_indices = None
    if indices_file and Path(indices_file).exists():
        print(f"Loading pre-computed sparse split indices from {indices_file}...")
        loaded_indices = np.load(indices_file)

    all_indices = {}
    total_dense_pts = 0
    total_sparse_pts = 0

    area_dirs = sorted([d for d in dense_path.iterdir() if d.is_dir() and d.name.startswith("Area_")])
    if not area_dirs:
        raise RuntimeError(f"No Area_* folders found in dense root: {dense_path}")

    print(f"\n--- Materializing Sparse25 ({keep_ratio*100:.1f}%) into {sparse_path} ---")
    for area_dir in area_dirs:
        area_name = area_dir.name
        sparse_area_dir = sparse_path / area_name
        sparse_area_dir.mkdir(parents=True, exist_ok=True)

        room_dirs = sorted([r for r in area_dir.iterdir() if r.is_dir()])
        for room_dir in room_dirs:
            room_name = room_dir.name
            sparse_room_dir = sparse_area_dir / room_name
            room_key = f"{area_name}/{room_name}"

            coord_path = room_dir / "coord.npy"
            color_path = room_dir / "color.npy"
            segment_path = room_dir / "segment.npy"

            if not (coord_path.exists() and color_path.exists()):
                continue

            dense_coord = np.load(coord_path)
            dense_color = np.load(color_path)
            dense_segment = np.load(segment_path) if segment_path.exists() else None
            n = dense_coord.shape[0]

            def _deterministic_indices():
                hash_val = int(hashlib.sha256(f"{area_name}_{room_name}_{keep_ratio}".encode()).hexdigest()[:8], 16)
                room_seed = (seed + hash_val) % (2**31 - 1)
                rng = np.random.default_rng(room_seed)
                k = max(1, int(round(n * keep_ratio)))
                return np.sort(rng.choice(n, k, replace=False))

            # Determine indices
            idx = None
            if loaded_indices is not None and room_key in loaded_indices:
                idx = loaded_indices[room_key]
            elif loaded_indices is not None and room_key.replace("/", "_") in loaded_indices:
                idx = loaded_indices[room_key.replace("/", "_")]

            if idx is not None:
                if len(idx) > 0 and (int(idx.max()) >= n or int(idx.min()) < 0):
                    if smoke_test:
                        print(
                            f"[Smoke-Test] Loaded split indices for {room_key} are out of bounds "
                            f"for room size {n} (max={int(idx.max())}); using deterministic synthetic split."
                        )
                        idx = _deterministic_indices()
                    else:
                        raise ValueError(
                            f"Loaded split indices for {room_key} are out of bounds for room size {n} "
                            f"(min={int(idx.min())}, max={int(idx.max())})."
                        )
            else:
                idx = _deterministic_indices()

            all_indices[room_key] = idx
            total_dense_pts += n
            total_sparse_pts += len(idx)

            # Check if already written with matching count
            target_coord = sparse_room_dir / "coord.npy"
            needs_write = True
            if target_coord.exists():
                try:
                    existing = np.load(target_coord, mmap_mode="r")
                    if len(existing) == len(idx):
                        needs_write = False
                except Exception:
                    needs_write = True

            if needs_write:
                sparse_room_dir.mkdir(parents=True, exist_ok=True)
                np.save(sparse_room_dir / "coord.npy", dense_coord[idx])
                np.save(sparse_room_dir / "color.npy", dense_color[idx])
                if dense_segment is not None:
                    np.save(sparse_room_dir / "segment.npy", dense_segment[idx])

    actual_ratio = total_sparse_pts / max(1, total_dense_pts)
    print(f"Materialized {len(all_indices)} rooms: {total_sparse_pts:,} / {total_dense_pts:,} pts (ratio: {actual_ratio:.4f})")

    # Export split indices and metadata if requested
    if export_indices_path:
        out_npz = Path(export_indices_path)
        out_npz.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out_npz, **all_indices)
        size_mb = out_npz.stat().st_size / (1024 ** 2)
        print(f"Exported deterministic sparse indices: {out_npz} ({size_mb:.2f} MB)")

        meta = {
            "keep_ratio": keep_ratio,
            "seed": seed,
            "num_rooms": len(all_indices),
            "total_dense_pts": total_dense_pts,
            "total_sparse_pts": total_sparse_pts,
            "actual_ratio": round(actual_ratio, 6),
            "created_at": time.ctime(),
        }
        meta_file = out_npz.parent / "split_metadata.json"
        meta_file.write_text(json.dumps(meta, indent=2))
        print(f"Exported split metadata: {meta_file}")

    return sparse_path


def validate_dataset(smoke_test=False):
    """Runs pcseg.data_check sanity checks on settings.DENSE and settings.SP25."""
    print("\n--- Validating Datasets (pcseg.data_check) ---")
    if smoke_test:
        from pcseg.data_check import _check_root
        problems = []
        # In smoke-test mode, Area 5 may have any number of synthetic rooms.
        # Pass actual Area 5 room count so _check_root verifies consistency between dense and sparse25.
        a5_rooms = len([r for r in (settings.DENSE / "Area_5").iterdir() if r.is_dir()]) if (settings.DENSE / "Area_5").is_dir() else None
        d = _check_root(settings.DENSE, "s3dis (dense)", True, problems, expect_a5=a5_rooms)
        s25 = _check_root(settings.SP25, "s3dis_sparse25", False, problems, expect_a5=a5_rooms)
        problems = [p for p in problems if "expected None" not in p]
        print("Smoke-test dataset validation:")
        print("  Dense rooms per area   :", d)
        print("  Sparse25 rooms per area:", s25)
        if problems:
            print("  Problems noted:", problems)
            return False
        print("  Smoke-test dataset validation PASSED.")
        return True
    else:
        from pcseg import data_check
        ok = data_check.check(verbose=True)
        if not ok:
            print("WARNING: Dataset validation detected potential problems (see above).")
        return ok
