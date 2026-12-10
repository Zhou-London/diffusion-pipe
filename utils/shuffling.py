from __future__ import annotations

import json
import random
from collections import defaultdict
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import numpy.typing as npt

CAPTION_PREFIXES_FILE = ".caption_prefixes.json"
CAPTION_PROTECTED_FILE = ".caption_protected.json"

SPARSE_REGIME_SCALE = 4.0
MAX_SPARSE_REGIME_PROB = 0.35
SPARSE_DROP_PROB_CAP = 0.80


def _sample_step_drop_probability(tag_dropout: float, rand: Callable[[], float]) -> float:
    if tag_dropout <= 0.0:
        return 0.0
    sparse_regime_probability = min(MAX_SPARSE_REGIME_PROB, SPARSE_REGIME_SCALE * tag_dropout)
    if rand() < sparse_regime_probability:
        sparse_drop_ceiling = max(tag_dropout, SPARSE_DROP_PROB_CAP)
        return tag_dropout + (sparse_drop_ceiling - tag_dropout) * rand()
    return tag_dropout


def load_caption_prefixes(directory: Path) -> dict[str, int]:
    prefixes_file = directory / CAPTION_PREFIXES_FILE
    if not prefixes_file.is_file():
        return {}
    try:
        loaded = json.loads(prefixes_file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(loaded, dict):
        return {}
    return {
        caption: count
        for caption, count in loaded.items()
        if isinstance(caption, str) and isinstance(count, int) and count > 0
    }


def load_caption_protected_tags(directory: Path) -> dict[str, frozenset[str]]:
    protected_file = directory / CAPTION_PROTECTED_FILE
    if not protected_file.is_file():
        return {}
    try:
        loaded = json.loads(protected_file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(loaded, dict):
        return {}
    return {
        caption: frozenset(tag for tag in tags if isinstance(tag, str) and tag)
        for caption, tags in loaded.items()
        if isinstance(caption, str) and isinstance(tags, list) and tags
    }


def transform_caption(
    caption: str,
    prefix_count: int = 0,
    shuffle: bool = False,
    tag_dropout: float = 0.0,
    delimiter: str = ", ",
    caption_prefix: str = "",
    rng: random.Random | None = None,
    protected_tags: Collection[str] = (),
) -> str:
    if not caption:
        return caption_prefix + caption
    tags = caption.split(delimiter)
    keep = min(max(prefix_count, 0), len(tags))
    head, tail = tags[:keep], tags[keep:]
    rand = rng.random if rng is not None else random.random
    shuffle_fn = rng.shuffle if rng is not None else random.shuffle
    if tag_dropout > 0.0 and tail:
        protected = set(protected_tags)
        drop_prob = _sample_step_drop_probability(tag_dropout, rand)
        tail = [tag for tag in tail if tag in protected or rand() >= drop_prob]
    if shuffle and len(tail) > 1:
        shuffle_fn(tail)
    return caption_prefix + delimiter.join([*head, *tail])


def shuffle_captions(
    captions: Sequence[str],
    count: int = 0,
    delimiter: str = ", ",
    caption_prefix: str = "",
    prefix_counts: Mapping[str, int] = {},
) -> list[str]:
    if count == 0:
        return [caption_prefix + caption for caption in captions]
    result: list[str] = []
    for caption in captions:
        keep = prefix_counts.get(caption, 0)
        for index in range(count):
            rng = random.Random(f"{keep}\0{caption}\0{index}")
            result.append(
                transform_caption(
                    caption,
                    prefix_count=keep,
                    shuffle=True,
                    delimiter=delimiter,
                    caption_prefix=caption_prefix,
                    rng=rng,
                )
            )
    return result


def _entries_by_image(bucket: object) -> tuple[dict[tuple[int, int], list[tuple[int, int]]], dict[tuple[int, int], int]]:
    cached = getattr(bucket, "_entries_by_image", None)
    if cached is not None:
        return cached  # type: ignore[no-any-return]
    entries: dict[tuple[int, int], list[tuple[int, int]]] = defaultdict(list)
    repeats_of: dict[tuple[int, int], int] = {}
    for ds_index, ds in enumerate(getattr(bucket, "datasets")):
        repeats = int(ds.num_repeats)
        for entry_index, latents_index in enumerate(ds.iteration_order["latents_idx"]):
            key = (ds_index, int(latents_index))
            entries[key].append((ds_index, entry_index))
            repeats_of[key] = repeats
    result = (dict(entries), repeats_of)
    setattr(bucket, "_entries_by_image", result)
    return result


def shuffle_bucket_for_epoch(
    bucket: object,
    seed: int,
    epoch: int,
    bucket_index: int,
) -> npt.NDArray[np.int64]:
    entries_of, repeats_of = _entries_by_image(bucket)
    batch_size = int(getattr(bucket, "global_batch_size"))
    if not entries_of or batch_size <= 0:
        empty = np.empty((0, 2), dtype=np.int64)
        setattr(bucket, "iteration_order", empty)
        return empty

    rng = random.Random(f"{seed}:{epoch}:bucket:{bucket_index}")
    all_images = sorted(entries_of)
    uses_of: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for image in all_images:
        uses: list[tuple[int, int]] = []
        for _ in range(repeats_of[image]):
            per_repeat = list(entries_of[image])
            rng.shuffle(per_repeat)
            uses.extend(per_repeat)
        uses_of[image] = uses

    max_uses = max(len(uses) for uses in uses_of.values())
    chosen_keys: list[tuple[int, int]] = []
    chosen_items: list[tuple[int, int]] = []
    for use_index in range(max_uses):
        active = [image for image in all_images if use_index < len(uses_of[image])]
        tail_length = len(chosen_keys) % batch_size
        # When the bucket has at least batch_size distinct images, keep the start of the next pass
        # disjoint from the leftover tail of the previous pass so boundary batches stay duplicate-free.
        if tail_length > 0 and len(active) >= batch_size:
            in_tail = set(chosen_keys[-tail_length:])
            outside_tail = [image for image in active if image not in in_tail]
            inside_tail = [image for image in active if image in in_tail]
            rng.shuffle(outside_tail)
            rng.shuffle(inside_tail)
            pass_keys = outside_tail + inside_tail
        else:
            pass_keys = list(active)
            rng.shuffle(pass_keys)
        chosen_keys.extend(pass_keys)
        chosen_items.extend(uses_of[image][use_index] for image in pass_keys)

    usable = (len(chosen_items) // batch_size) * batch_size
    order = np.array(chosen_items[:usable], dtype=np.int64) if usable else np.empty((0, 2), dtype=np.int64)
    setattr(bucket, "iteration_order", order)
    return order


def shuffle_dataset_for_epoch(dataset: object, seed: int, epoch: int) -> list[tuple[int, int]]:
    buckets = getattr(dataset, "buckets")
    target_length = len(getattr(dataset, "iteration_order"))
    for bucket_index, bucket in enumerate(buckets):
        shuffle_bucket_for_epoch(bucket, seed, epoch, bucket_index)
    bucket_sequence = [bucket_index for bucket_index, bucket in enumerate(buckets) for _ in range(len(bucket))]
    random.Random(f"{seed}:{epoch}:order").shuffle(bucket_sequence)
    next_in_bucket = [0] * len(buckets)
    order: list[tuple[int, int]] = []
    for bucket_index in bucket_sequence[:target_length]:
        order.append((bucket_index, next_in_bucket[bucket_index]))
        next_in_bucket[bucket_index] += 1
    setattr(dataset, "iteration_order", order)
    setattr(dataset, "_shuffled_epoch", epoch)
    return order


class EpochBatchSampler:
    def __init__(self, loader: object, start_index: int = 0) -> None:
        self.loader = loader
        self.start_index = max(start_index, 0)

    def __len__(self) -> int:
        return len(getattr(self.loader, "dataset"))

    def __iter__(self) -> Iterator[tuple[int, int]]:
        epoch = int(getattr(self.loader, "epoch"))
        dataset_len = len(getattr(self.loader, "dataset"))
        for index in range(self.start_index, dataset_len):
            yield (epoch, index)
