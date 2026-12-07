# Single-GPU PumpkinNet configuration for user-supplied data.

weight = None

resume = False

evaluate = True

test_only = False

seed = 20261008

num_worker = 2

batch_size = 1

gradient_accumulation_steps = 1

batch_size_val = 1

batch_size_test = 1

clip_grad = 10.0

sync_bn = False

enable_amp = True

amp_dtype = 'bfloat16'

empty_cache = False

empty_cache_per_epoch = False

find_unused_parameters = False

enable_wandb = False

wandb_project = 'pointcept'

wandb_key = None

mix_prob = 0.0

param_dicts = None

model = {'type': 'PumpkinNet',
 'student_model': {'type': 'DefaultSegmentorV2',
                   'num_classes': 3,
                   'backbone_out_channels': 1728,
                   'backbone': {'type': 'PT-v3m2-RandLFA-v1',
                                'in_channels': 3,
                                'order': ('z', 'z-trans', 'hilbert', 'hilbert-trans'),
                                'stride': (2, 2, 2, 2),
                                'enc_depths': (3, 3, 3, 12, 3),
                                'enc_channels': (64, 128, 256, 512, 768),
                                'enc_num_head': (4, 8, 16, 32, 48),
                                'enc_patch_size': (1024, 1024, 1024, 1024, 1024),
                                'mlp_ratio': 4,
                                'qkv_bias': True,
                                'qk_scale': None,
                                'attn_drop': 0.0,
                                'proj_drop': 0.0,
                                'drop_path': 0.3,
                                'shuffle_orders': True,
                                'pre_norm': True,
                                'enable_rpe': False,
                                'enable_flash': True,
                                'upcast_attention': False,
                                'upcast_softmax': False,
                                'traceable': False,
                                'mask_token': False,
                                'enc_mode': True,
                                'freeze_encoder': False,
                                'randlfa_cfg': {'num_neighbors': 16,
                                                'geometry_hidden_channels': 32,
                                                'chunk_size': 16384,
                                                'rigd_mode': 'real',
                                                'epsilon': 1e-06,
                                                'zero_init_output': True,
                                                'use_checkpoint': True}},
                   'freeze_backbone': False,
                   'criteria': [{'type': 'CrossEntropyLoss',
                                 'weight': [0.5395669706602334,
                                            1.6391187043501387,
                                            0.821314324989628],
                                 'loss_weight': 1.0,
                                 'ignore_index': -1},
                                {'type': 'LovaszLoss',
                                 'mode': 'multiclass',
                                 'loss_weight': 1.0,
                                 'ignore_index': -1}]},
 'feature_dim': 1728,
 'projection_dim': 64,
 'num_classes': 3,
 'ignore_index': -1,
 'memory_bank_size': 4096,
 'memory_samples_per_class': 256,
 'density_k': 16,
 'anchor_topk': 64,
 'density_max_candidates': 1024,
 'view_feature_noise_std': 0.01,
 'view_feature_drop_prob': 0.05,
 'view_coord_jitter_std': 0.002,
 'pseudo_conf_threshold': 0.95,
 'contrast_temperature': 0.1,
 'enable_grid_geometry': True,
 'allow_xy_reflection': True,
 'geometry_knn': 16,
 'feature_knn': 16,
 'feature_distance_chunk_size': 4096,
 'hardness_quantile_low': 0.05,
 'hardness_quantile_high': 0.95,
 'geometry_hardness_weight': 0.5,
 'feature_hardness_weight': 0.5,
 'hardness_strength': 1.0,
 'hardness_weight_min': 0.5,
 'hardness_weight_max': 2.0,
 'ema_decay_max': 0.999,
 'cgaf_cfg': {'causal_enabled': True,
              'attention_enabled': True,
              'growth_enabled': True,
              'causal_hidden_channels': 64,
              'intervention_probability': 0.5,
              'causal_consistency_max_points': 16384,
              'causal_loss_weight': 0.01,
              'attention_reduction': 4,
              'attention_chunk_size': 4096,
              'attention_use_checkpoint': True,
              'causal_residual_scale_init': 0.1,
              'growth_hidden_channels': 64,
              'growth_knn': 16,
              'growth_aggregation': 'max',
              'growth_chunk_size': 64,
              'growth_use_checkpoint': True,
              'growth_residual_scale_init': 0.1},
 'input_feature_mode': 'xyz_fullplant_mean_unit_radius'}

optimizer = {'type': 'AdamW', 'lr': 0.0001, 'weight_decay': 0.01}

scheduler = {'type': 'OneCycleLR',
 'max_lr': 0.0001,
 'pct_start': 0.1,
 'anneal_strategy': 'cos',
 'div_factor': 10.0,
 'final_div_factor': 100.0}

semi_supervised = {'initial_weight': None,
 'unlabeled_batch_size_per_gpu': 1,
 'labeled_anchor_weight': 0.1,
 'unsupervised_weight': 0.1,
 'unsupervised_warmup_steps': 20,
 'intra_loss_weight': 1.0,
 'cross_loss_weight': 1.0,
 'memory_samples_per_class': 256,
 'anchor_refresh_interval': 4}

cpu_gradient_offload = {'enabled': True,
 'expected_backward_calls': 3,
 'offload_after_backward_calls': (1, 2),
 'restore_after_backward_call': 3,
 'persistent_cpu_buffers': True,
 'empty_cache_after_offload': True,
 'accumulation_order': 'labeled_plus_view1_plus_view2'}

input_feature_protocol = 'xyz_fullplant_mean_unit_radius'

save_path = 'runs/pumpkinnet'

epoch = 30

eval_epoch = 30

train = {'type': 'PumpkinNetTrainer'}

hooks = [{'type': 'ModelHook'},
 {'type': 'IterationTimer', 'warmup_iter': 2},
 {'type': 'InformationWriter'},
 {'type': 'PumpkinNetValidation'}]
