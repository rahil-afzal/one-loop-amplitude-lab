from __future__ import annotations

from dataclasses import dataclass
from importlib import resources
from pathlib import Path


@dataclass(frozen=True)
class Task:
    name: str
    derivation_prompt: str
    profile_path: Path | None = None
    channel: str | None = None
    run_name: str | None = None

    @classmethod
    def load(
        cls, name_or_path: str | Path = "phi4_dim4", channel: str | None = None
    ) -> Task:
        folder = Path(name_or_path)
        if not folder.is_dir():
            folder = Path(str(resources.files("amplitude_lab") / "tasks" / name_or_path))
        if not folder.is_dir():
            raise FileNotFoundError(f"no task folder {name_or_path!r}")
        derivation_file = folder / "derivation.md"
        if not derivation_file.is_file():
            raise FileNotFoundError(f"task folder {folder} has no derivation.md")
        profile_file = folder / "profile.json"
        task_name = folder.name
        if task_name == "scalar_eft_one_loop_amplitudes":
            selected_channel = normalize_scalar_eft_channel(channel or "both")
            prompt = derivation_file.read_text(encoding="utf-8")
            prompt += f"\n\nSelected channel for this run: {selected_channel}."
            return cls(
                name=task_name,
                derivation_prompt=prompt,
                profile_path=profile_file if profile_file.is_file() else None,
                channel=selected_channel,
                run_name=f"scalar_eft_amplitudes_{selected_channel}",
            )
        if channel is not None:
            raise ValueError("--channel is only supported by scalar_eft_one_loop_amplitudes")
        return cls(
            name=task_name,
            derivation_prompt=derivation_file.read_text(encoding="utf-8"),
            profile_path=profile_file if profile_file.is_file() else None,
        )


def normalize_scalar_eft_channel(channel: str) -> str:
    aliases = {
        "both": "both",
        "all": "both",
        "a1": "A1",
        "1": "A1",
        "phi1phi1": "A1",
        "a12": "A12",
        "12": "A12",
        "phi1phi2": "A12",
    }
    try:
        return aliases[channel.strip().lower()]
    except (AttributeError, KeyError):
        raise ValueError(
            "channel must be one of both, A1, A12, all, 1, phi1phi1, 12, or phi1phi2"
        ) from None
