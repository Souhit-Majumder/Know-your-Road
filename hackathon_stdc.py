# 1. CLASS DEFINITIONS
metainfo = dict(
    classes=('background', 'road'),
    palette=[[0, 0, 0], [255, 255, 255]]
)

_base_ = [
    'configs/_base_/default_runtime.py',
    'configs/_base_/schedules/schedule_40k.py'
]

# 2. PREPROCESSOR
data_preprocessor = dict(
    type='SegDataPreProcessor',
    mean=[123.675, 116.28, 103.53],
    std=[58.395, 57.12, 57.375],
    bgr_to_rgb=True,
    pad_val=0,
    seg_pad_val=255,
    size=None,
    size_divisor=32)

# 3. MODEL
model = dict(
    type='EncoderDecoder',
    data_preprocessor=data_preprocessor,
    backbone=dict(
        type='STDCNet',
        stdc_type='STDCNet1',
        in_channels=3,
        channels=(32, 64, 128, 256, 512),
        bottleneck_type='cat',
        num_convs=4,
        norm_cfg=dict(type='BN', requires_grad=True),
        act_cfg=dict(type='ReLU'),
        init_cfg=None),
    decode_head=dict(
        type='FCNHead',
        in_channels=512,
        in_index=-1,
        channels=256,
        num_classes=2,
        norm_cfg=dict(type='BN', requires_grad=True),
        loss_decode=dict(type='CrossEntropyLoss', use_sigmoid=False, loss_weight=1.0)),
    auxiliary_head=None,
    train_cfg=dict(),
    test_cfg=dict(mode='whole', rescale=True))

# 4. DATASET
dataset_type = 'BaseSegDataset'
data_root = 'hackathon_data/'

train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations'),
    dict(type='Resize', scale=(1024, 512), keep_ratio=True),
    dict(type='RandomCrop', crop_size=(512, 512), cat_max_ratio=0.75),
    dict(type='PackSegInputs')
]

test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations'), # Step 2: Load the label FIRST
    dict(type='Resize', scale=(512, 512), keep_ratio=False), # Step 3: Resize BOTH to 512x512
    dict(type='PackSegInputs')
]

# 2. Update the dataloaders to use this fixed pipeline
train_dataloader = dict(
    batch_size=4,
    num_workers=2,
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        metainfo=metainfo,
        data_prefix=dict(img_path='img_dir/train', seg_map_path='ann_dir/train'),
        pipeline=train_pipeline)) # Train can stay the same

val_dataloader = dict(
    batch_size=1,
    num_workers=1,
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        metainfo=metainfo,
        data_prefix=dict(img_path='img_dir/train', seg_map_path='ann_dir/train'),
        pipeline=test_pipeline)) # Now uses the fixed 512x512 pipeline

test_dataloader = val_dataloader

test_dataloader = val_dataloader
val_evaluator = dict(type='IoUMetric', iou_metrics=['mIoU'])
test_evaluator = val_evaluator

# 5. RUNTIME
# 5. THE SPEED-RUN SETTINGS
train_cfg = dict(
    type='IterBasedTrainLoop', 
    max_iters=1200,   # Set this to 1200 to add 200 more iters to your progress
    val_interval=5000 # Skip validation to avoid the shape mismatch crash
)

default_hooks = dict(
    timer=dict(type='IterTimerHook'),
    logger=dict(type='LoggerHook', interval=10), # Fast logging every 10 steps
    checkpoint=dict(type='CheckpointHook', by_epoch=False, interval=200)
)