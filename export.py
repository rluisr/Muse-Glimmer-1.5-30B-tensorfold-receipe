"""Export the pinned Muse BF16 checkpoint as TensorFold NVFP4 v1. Python 3.11+."""

import hashlib
import json
import shutil
import struct
import subprocess
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
src, dst = map(Path, sys.argv[1:])
dst.mkdir(parents=True, exist_ok=False)
subprocess.run(["sha256sum", "-c", here / "source.sha256"], cwd=src, check=True)
index = {}
total = count = 0


def export_shard(path, worker):
    global total, count
    with path.open("rb") as f, (dst / path.name).open("xb") as out:
        size = int.from_bytes(f.read(8), "little")
        header = json.loads(f.read(size))
        new = {"__metadata__": {"format": "tensorfold_nvfp4_v1"}}
        offset = 0
        for key, info in header.items():
            if not (key.startswith("model.language_model.") or key == "lm_head.weight"):
                continue
            lo, hi = info["data_offsets"]
            assert info["dtype"] == "BF16" and key not in index
            index[key] = path.name
            if key.endswith("_proj.weight"):
                n, k = info["shape"]
                assert hi - lo == n * k * 2
                length = n * k // 16 * 9 + 4
                new[key] = {"dtype": "U8", "shape": [length]}
                count += 1
            else:
                length = hi - lo
                new[key] = info.copy()
            new[key]["data_offsets"] = [offset, offset + length]
            offset += length
        data = json.dumps(new, separators=(",", ":")).encode()
        data += b" " * (-len(data) % 8)
        out.write(struct.pack("<Q", len(data)))
        out.write(data)
        for key, info in new.items():
            if key == "__metadata__":
                continue
            lo, hi = header[key]["data_offsets"]
            f.seek(8 + size + lo)
            if info["dtype"] == "U8":
                worker.stdin.write(struct.pack("<II", *header[key]["shape"]))
                worker.stdin.write(f.read(hi - lo))
                worker.stdin.flush()
                length = info["shape"][0]
                packed = worker.stdout.read(length)
                if len(packed) != length:
                    raise RuntimeError(f"short CUDA output for {key}")
                out.write(packed)
            else:
                for pos in range(lo, hi, 8 << 20):
                    out.write(f.read(min(hi - pos, 8 << 20)))
        assert out.tell() == 8 + len(data) + offset
        total += offset
        print(path.name, offset, flush=True)


with subprocess.Popen([here / "export-nvfp4"], stdin=subprocess.PIPE, stdout=subprocess.PIPE) as worker:
    for num in range(1, 13):
        export_shard(src / f"model-{num:05d}-of-00012.safetensors", worker)
    worker.stdin.close()
    if worker.wait():
        raise RuntimeError("CUDA conversion failed")

assert count == 416 and len(index) == 627 and total == 19_536_704_512 + 416 * 4
for name in ("LICENSE", "USAGE_POLICY.md", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "generation_config.json"):
    shutil.copyfile(src / name, dst / name)
config = json.loads((src / "config.json").read_text())
config["quantization_config"] = {"quant_method": "tensorfold_nvfp4_v1", "group_size": 16}
for name, value in [("config.json", config), ("model.safetensors.index.json", {"metadata": {"total_size": total}, "weight_map": index})]:
    (dst / name).write_text(json.dumps(value, indent=2) + "\n")
with (dst / "SHA256SUMS").open("x") as sums:
    for path in sorted(dst.iterdir()):
        if path.name != "SHA256SUMS":
            with path.open("rb") as f:
                print(hashlib.file_digest(f, "sha256").hexdigest(), path.name, sep="  ", file=sums)
