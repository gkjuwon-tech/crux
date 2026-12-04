"""Non-LLM UTF-8 byte codec, structural feature hashing, and streaming Parquet loaders."""

from crux_model.data.byte_codec import (
    BOS_BYTE,
    BYTE_VOCAB_SIZE,
    DEFAULT_STRUCT_DIM,
    EOS_BYTE,
    HYPE_WORDS,
    PAD_BYTE,
    SEP_BYTE,
    decode_byte_spans,
    encode_structural_channels,
    encode_utf8_bytes,
    inject_adversarial_hype,
    parse_json_str_list,
    signed_hash_bag,
)
from crux_model.data.streaming_dataset import (
    CruxStreamingItemDataset,
    CruxStreamingTwinDataset,
    JointBatchIterator,
    JointCruxDataModule,
)

__all__ = [
    "BOS_BYTE",
    "BYTE_VOCAB_SIZE",
    "DEFAULT_STRUCT_DIM",
    "EOS_BYTE",
    "HYPE_WORDS",
    "PAD_BYTE",
    "SEP_BYTE",
    "CruxStreamingItemDataset",
    "CruxStreamingTwinDataset",
    "JointBatchIterator",
    "JointCruxDataModule",
    "decode_byte_spans",
    "encode_structural_channels",
    "encode_utf8_bytes",
    "inject_adversarial_hype",
    "parse_json_str_list",
    "signed_hash_bag",
]
