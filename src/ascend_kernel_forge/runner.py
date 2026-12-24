"""Lightweight Hardened Container Security Contract & Runner (`runner.py`).

Zero heavy dependencies (Python stdlib only). Defines the production container
isolation flags (`--network=none`, `--cap-drop=ALL`, `--read-only`,
`--security-opt=no-new-privileges:true`, `--pids-limit`, writable `/tmp` tmpfs)
recommended in `docs/THREAT_MODEL.md` §3 for untrusted / multi-tenant GPU & NPU
kernel evaluation, plus unified `--hmac-key-file` staging for parent-verified
referee verdicts.
"""
from __future__ import annotations

import pathlib
import secrets
import shlex
import subprocess
from dataclasses import dataclass, field

from .sandbox import kill_process_group


def _timeout_result(timeout_sec: int, exc: subprocess.TimeoutExpired) -> tuple[int, str]:
    out = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
    err = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
    return 124, f"EXIT=124 TIMEOUT after {timeout_sec}s\n{out}\n{err}"


@dataclass(frozen=True)
class ContainerSecurityPolicy:
    """Declarative OCI/Docker container isolation flags (Fail-Closed defaults)."""

    network_mode: str = "none"
    drop_all_caps: bool = True
    read_only_rootfs: bool = True
    no_new_privileges: bool = True
    tmpfs_tmp_mb: int = 512
    tmpfs_noexec: bool = False  # Set True for pure-Python; False allows Triton/CANN JIT `.so` load in /tmp
    pids_limit: int = 256
    memory_limit: str | None = None
    user: str | None = None

    def to_docker_args(self) -> list[str]:
        if not self.network_mode or any(c.isspace() for c in self.network_mode):
            raise ValueError(f"Invalid container network_mode: {self.network_mode!r}")
        if self.tmpfs_tmp_mb < 16:
            raise ValueError(f"tmpfs_tmp_mb must be >= 16, got {self.tmpfs_tmp_mb}")
        if self.pids_limit < 8:
            raise ValueError(f"pids_limit must be >= 8, got {self.pids_limit}")
        args: list[str] = [f"--network={self.network_mode}"]
        if self.drop_all_caps:
            args.append("--cap-drop=ALL")
        if self.read_only_rootfs:
            args.append("--read-only")
        if self.no_new_privileges:
            args.append("--security-opt=no-new-privileges:true")
        tmpfs_opts = f"rw,nosuid,nodev,size={self.tmpfs_tmp_mb}m"
        if self.tmpfs_noexec:
            tmpfs_opts += ",noexec"
        args.extend(["--tmpfs", f"/tmp:{tmpfs_opts}"])
        args.append(f"--pids-limit={self.pids_limit}")
        if self.memory_limit:
            if any(c.isspace() for c in self.memory_limit):
                raise ValueError(f"Invalid container memory_limit: {self.memory_limit!r}")
            args.append(f"--memory={self.memory_limit}")
        if self.user:
            if any(c.isspace() for c in self.user):
                raise ValueError(f"Invalid container user: {self.user!r}")
            args.extend(["--user", self.user])
        return args


@dataclass
class ContainerRunner:
    """Backend-agnostic hardened container runner for CPU, Ascend, CUDA, MetaX, and ROCm harnesses."""

    image: str
    device_backend: str = "cpu"  # "cpu" | "ascend" | "cuda" | "metax" | "rocm"
    device_id: int = 0
    env_setup_script: str | None = None
    extra_ro_mounts: list[tuple[str, str]] = field(default_factory=list)
    security_policy: ContainerSecurityPolicy = field(default_factory=ContainerSecurityPolicy)
    timeout_sec: int = 420
    docker_bin: str = "docker"
    runner_mode: str = "hardened_container"

    def _device_args(self) -> list[str]:
        b = self.device_backend.lower()
        if b == "cpu":
            return []
        if b == "ascend":
            return [
                f"--device=/dev/davinci{self.device_id}",
                "--device=/dev/davinci_manager",
                "--device=/dev/devmm_svm",
                "--device=/dev/hisi_hdc",
            ]
        if b == "cuda":
            return ["--gpus", f"device={self.device_id}"]
        if b == "metax":
            return ["--device=/dev/dri", "--device=/dev/mxcd"]
        if b == "rocm":
            return ["--device=/dev/kfd", "--device=/dev/dri"]
        raise ValueError(f"Unsupported container device_backend: {self.device_backend!r}")

    def _base_args(self) -> list[str]:
        cmd = [self.docker_bin, "run", "--rm", *self.security_policy.to_docker_args(), *self._device_args()]
        for host_path, container_path in self.extra_ro_mounts:
            cmd.extend(["-v", f"{host_path}:{container_path}:ro"])
        return cmd

    def build_harness_command(
        self,
        harness_path: pathlib.Path,
        candidate_path: pathlib.Path,
        result_json_path: pathlib.Path,
        soc_version: str,
        *,
        hmac_key_file: pathlib.Path | None = None,
        container_name: str | None = None,
    ) -> list[str]:
        h_abs = harness_path.resolve()
        c_abs = candidate_path.resolve()
        out_dir = result_json_path.resolve().parent
        out_dir.mkdir(parents=True, exist_ok=True)

        prefix = (
            f"if [ -f {shlex.quote(self.env_setup_script)} ]; then source {shlex.quote(self.env_setup_script)}; fi && "
            if self.env_setup_script
            else ""
        )
        hmac_flag = ""
        hmac_mount: list[str] = []
        if hmac_key_file is not None:
            k_abs = hmac_key_file.resolve()
            # Note: host UID creating 0600 key must match container user UID for read/unlink
            hmac_mount = ["-v", f"{k_abs.parent}:/akf_hmac:rw"]
            hmac_flag = f" --hmac-key-file /akf_hmac/{shlex.quote(k_abs.name)}"

        name_args = ["--name", container_name] if container_name else []
        inner = (
            f"{prefix}HOME=/tmp TMPDIR=/tmp TRITON_CACHE_DIR=/tmp/triton_cache PYTHONUNBUFFERED=1 "
            f"python3 /akf_harness/{shlex.quote(h_abs.name)} "
            f"--candidate /akf_cand/{shlex.quote(c_abs.name)} "
            f"--soc {shlex.quote(soc_version)} "
            f"--result-json /akf_out/{shlex.quote(result_json_path.name)}{hmac_flag}"
        )
        return [
            *self._base_args(),
            *name_args,
            "-v",
            f"{h_abs.parent}:/akf_harness:ro",
            "-v",
            f"{c_abs}:/akf_cand/{c_abs.name}:ro",
            "-v",
            f"{out_dir}:/akf_out:rw",
            *hmac_mount,
            self.image,
            "bash",
            "-lc",
            inner,
        ]

    def _force_rm_container(self, container_name: str) -> None:
        try:
            subprocess.run(
                [self.docker_bin, "rm", "-f", container_name],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
        except Exception:
            pass

    def run_harness(
        self,
        harness_path: pathlib.Path,
        candidate_path: pathlib.Path,
        result_json_path: pathlib.Path,
        soc_version: str,
        workdir: pathlib.Path,
        *,
        hmac_key_file: pathlib.Path | None = None,
    ) -> tuple[int, str]:
        del workdir
        cname = f"akf-{secrets.token_hex(6)}"
        cmd = self.build_harness_command(
            harness_path,
            candidate_path,
            result_json_path,
            soc_version,
            hmac_key_file=hmac_key_file,
            container_name=cname,
        )
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        try:
            stdout, stderr = proc.communicate(timeout=self.timeout_sec)
            return (proc.returncode if proc.returncode is not None else 1), (stdout or "") + "\n" + (stderr or "")
        except subprocess.TimeoutExpired as exc:
            self._force_rm_container(cname)
            kill_process_group(proc)
            return _timeout_result(self.timeout_sec, exc)
        finally:
            kill_process_group(proc)
