"""Compare the training reader against original 5090 recordings.

Set OPENPI_SOFT_SIM_REPACK_ROOT to the parent of datasets/ and datasets_packed/.
"""

import json
import os
from pathlib import Path

import av
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from torch.utils.data import DataLoader
from torch.utils.data import Subset

from force_encoder.data import preprocess_image
from force_encoder.train import PROJECT_ROOT
from force_encoder.train import make_dataset
from force_encoder.train import read_config

_EPISODE_IDENTITY = ["episode_index", "length", "dataset_from_index", "dataset_to_index"]


def _episodes(root, columns):
    paths = sorted((root / "meta/episodes").glob("chunk-*/file-*.parquet"))
    return pa.concat_tables([pq.read_table(path, columns=columns) for path in paths]).sort_by("episode_index")


def _training_columns(root):
    paths = sorted((root / "data").glob("chunk-*/file-*.parquet"))
    columns = ["index", "episode_index", "frame_index", "timestamp", "observation.state", "action"]
    return pa.concat_tables([pq.read_table(path, columns=columns) for path in paths]).sort_by("index")


@pytest.mark.parametrize("task", ["move_stapler_pad", "grab_roller"])
def test_packed_soft_sim_matches_original_recording(task):
    dataset_root = os.getenv("OPENPI_SOFT_SIM_REPACK_ROOT")
    if not dataset_root:
        pytest.skip("Set OPENPI_SOFT_SIM_REPACK_ROOT to run against real recordings")
    original = Path(dataset_root) / "datasets" / task
    packed = Path(dataset_root) / "datasets_packed" / task
    original_info = json.loads((original / "meta/info.json").read_text())
    packed_info = json.loads((packed / "meta/info.json").read_text())
    assert original_info["codebase_version"] == packed_info["codebase_version"] == "v3.0"
    assert original_info["features"] == packed_info["features"]
    assert original_info["fps"] == packed_info["fps"]
    config = read_config(PROJECT_ROOT / "config/train/encoder/force_encoder_soft_sim.yaml")
    source = next(source for source in config["data"]["sources"] if source["name"] == task)
    config["data"]["sources"] = [dict(source, root=packed)]
    keys = config["data"]["video_keys"]
    video_shard_columns = [[f"videos/{key}/chunk_index", f"videos/{key}/file_index"] for key in keys]
    data_columns = ["data/chunk_index", "data/file_index"]
    shard_columns = [data_columns, *video_shard_columns]
    episode_columns = [*_EPISODE_IDENTITY, *(column for pair in shard_columns for column in pair)]
    original_episodes = _episodes(original, episode_columns)
    packed_episodes = _episodes(packed, episode_columns)
    assert original_episodes.select(_EPISODE_IDENTITY).equals(packed_episodes.select(_EPISODE_IDENTITY))
    assert _training_columns(original).equals(_training_columns(packed))
    original_rows = {row["episode_index"]: row for row in original_episodes.to_pylist()}
    packed_rows = packed_episodes.to_pylist()
    for columns in shard_columns:
        original_shards = {tuple(row[column] for column in columns) for row in original_rows.values()}
        packed_shards = {tuple(row[column] for column in columns) for row in packed_rows}
        assert len(packed_shards) < len(original_shards), columns

    dataset = make_dataset(config, "all")
    try:
        rows = [row for row in packed_rows if row["length"] >= dataset.clip_span]
        shards = [tuple(row[column] for column in data_columns) for row in rows]
        boundary = next(i for i in range(1, len(rows)) if shards[i - 1] != shards[i])
        selected = {rows[i]["episode_index"] for i in (0, 1, boundary - 1, boundary, -1)}
        sample_indices = []
        start = 0
        for row in rows:
            count = (row["length"] - dataset.clip_span) // dataset.frame_stride + 1
            for key in keys:
                for index, frame_index in ((start, 0), (start + count - 1, (count - 1) * dataset.frame_stride)):
                    metadata = dataset.sample_metadata(index)
                    assert metadata["episode_index"] == row["episode_index"]
                    assert metadata["video_key"] == key
                    assert metadata["frame_index"] == frame_index
                    assert metadata["frame_indices"][-1] < row["length"]
                    if row["episode_index"] in selected:
                        sample_indices.append(index)
                start += count
        assert start == len(dataset)

        loader = DataLoader(Subset(dataset, sample_indices), batch_size=2, num_workers=2)
        for batch, first, last in zip(loader, sample_indices[::2], sample_indices[1::2], strict=True):
            expected = [dataset.sample_metadata(i) for i in (first, last)]
            key = expected[0]["video_key"]
            row = original_rows[expected[0]["episode_index"]]
            # Read the original per-episode video from frame zero, independently
            # of the training reader's packed MP4 timestamp and seek logic.
            original_path = original / original_info["video_path"].format(
                video_key=key, chunk_index=row[f"videos/{key}/chunk_index"], file_index=row[f"videos/{key}/file_index"]
            )
            wanted = {frame for metadata in expected for frame in metadata["frame_indices"]}
            with av.open(str(original_path)) as video:
                frames = {
                    i: preprocess_image(frame.to_image(), dataset.image_size)
                    for i, frame in enumerate(video.decode(video=0))
                    if i in wanted
                }
            for clip, metadata in zip(batch, expected, strict=True):
                reference = torch.stack([frames[i] for i in metadata["frame_indices"]], dim=1)
                torch.testing.assert_close(clip, reference, atol=0, rtol=0, msg=str(metadata))
    finally:
        dataset.close()
