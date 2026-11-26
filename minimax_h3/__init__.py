from .checkpoints import LarkspurH3SegmentCheckpoint, LarkspurH3SegmentCheckpointLoad
from .conditioning import LarkspurH3SegmentConditioning
from .first_pass import LarkspurH3MultiSegmentGenerate
from .ops import (
    LarkspurH3SecondPassBatchAppend,
    LarkspurH3SecondPassEntryPack,
    LarkspurH3SecondPassLock,
    LarkspurH3SecondPassResize,
    LarkspurH3SegmentJoin,
    LarkspurH3SegmentResultPrepare,
    LarkspurH3SegmentSampler,
    LarkspurH3SegmentTrim,
)
from .second_pass import (
    LarkspurH3MultiSegmentLatentSecondPass,
    LarkspurH3MultiSegmentSecondPass,
    LarkspurH3SecondPassBatchParser,
    LarkspurH3SecondPassUpscale,
)

H3_NODES = (
    LarkspurH3MultiSegmentGenerate,
    LarkspurH3MultiSegmentSecondPass,
    LarkspurH3MultiSegmentLatentSecondPass,
    LarkspurH3SecondPassUpscale,
    LarkspurH3SecondPassBatchParser,
    LarkspurH3SegmentConditioning,
    LarkspurH3SegmentTrim,
    LarkspurH3SegmentJoin,
    LarkspurH3SegmentResultPrepare,
    LarkspurH3SegmentSampler,
    LarkspurH3SecondPassResize,
    LarkspurH3SecondPassEntryPack,
    LarkspurH3SecondPassBatchAppend,
    LarkspurH3SecondPassLock,
    LarkspurH3SegmentCheckpoint,
    LarkspurH3SegmentCheckpointLoad,
)

__all__ = [
    "H3_NODES",
    *(cls.__name__ for cls in H3_NODES),
]
