"""
mixtures.py

Defines a registry of dataset mixtures and weights for the Open-X Embodiment Datasets. Each dataset is associated with
a float "sampling weight"
"""

from typing import Dict, List, Tuple


# Dataset mixture name mapped to a list of tuples containing:
## {nakename: [(data_name, sampling_weight, robot_type)] }
DATASET_NAMED_MIXTURES = {
    # Two robot_type values => two embodiment tags => mixture merges metadata per tag (video res/fps can differ).
    "ego": [
        # ("EgoExoLearn", 1.0, "ego_data_egoexo"),
        # ("egodex_fps1", 1.0, "ego_data_egodex"),
        # ("GenEgoData", 1.0, "ego_data_gen"),
        ("0_30_s_activitynetqa_test", 1.0, "ego_data_0_30_s_activitynetqa"),
    ],
    "ego1": [
        ("EgoExoLearn_1fps", 1.0, "ego_data_egoexo_1fps"),
        ("GenEgoData", 1.0, "ego_data_gen"),
        ("0_30_s_NextQA", 1.0, "ego_data_0_30_s_NextQA"),
        ("0_30_s_academic_v0_1", 1.0, "ego_data_0_30_s_academic_v0_1"),
        ("0_30_s_activitynetqa", 1.0, "ego_data_0_30_s_activitynetqa"),
        ("0_30_s_youtube_v0_1", 1.0, "ego_data_0_30_s_youtube_v0_1"),
        ("1_2_m_academic_v0_1", 1.0, "ego_data_1_2_m_academic_v0_1"),
        ("1_2_m_activitynetqa", 1.0, "ego_data_1_2_m_activitynetqa"),
        ("1_2_m_nextqa", 1.0, "ego_data_1_2_m_nextqa"),
        ("1_2_m_youtube_v0_1", 1.0, "ego_data_1_2_m_youtube_v0_1"),
        ("2_3_m_academic_v0_1", 1.0, "ego_data_2_3_m_academic_v0_1"),
        ("2_3_m_activitynetqa", 1.0, "ego_data_2_3_m_activitynetqa"),
        ("2_3_m_nextqa", 1.0, "ego_data_2_3_m_nextqa"),
        ("2_3_m_youtube_v0_1", 1.0, "ego_data_2_3_m_youtube_v0_1"),
        ("30_60_s_academic_v0_1", 1.0, "ego_data_30_60_s_academic_v0_1"),
        ("30_60_s_activitynetqa", 1.0, "ego_data_30_60_s_activitynetqa"),
        ("30_60_s_nextqa", 1.0, "ego_data_30_60_s_nextqa"),
        ("30_60_s_youtube_v0_1", 1.0, "ego_data_30_60_s_youtube_v0_1"),
        ("egodex_1fps", 1.0, "egodex_1fps_refreshed"),
    #     ("robobrain-dex/Open_the_drawer", 1.0, "robobrain-dex"),
    #     ("robobrain-dex/close_the_laptop", 1.0, "robobrain-dex"),
    #    # ("robobrain-dex/heat_the_toast_slices", 1.0, "robobrain-dex"),
    #     # ("robobrain-dex/lerobot_push_box_9d", 1.0, "robobrain-dex"),  # 48-dim, no annotation column
    #     # ("robobrain-dex/lerobot_table_cleanup_9d", 1.0, "robobrain-dex"),  # 48-dim, no annotation column
    #     #("robobrain-dex/make_a_cup_of_tea_by_pouring", 1.0, "robobrain-dex"),
    #     ("robobrain-dex/pick_the_bottle_to_the_basket", 1.0, "robobrain-dex"),
    #     ("robobrain-dex/put_the_apples_on_the_plate_place", 1.0, "robobrain-dex"),
    #     ("robobrain-dex/put_the_apples_on_the_plate_place_1", 1.0, "robobrain-dex"),
    #     ("robobrain-dex/put_the_apples_on_the_plate_place_10", 1.0, "robobrain-dex"),
    #     ("robobrain-dex/put_the_apples_on_the_plate_place_50", 1.0, "robobrain-dex"),
    #     ("robobrain-dex/Stacked_bowls_pink_and_blue", 1.0, "robobrain-dex"),
    #     ("robobrain-dex/place_the_food_on_the_plate_pink_and_blue_bowl", 1.0, "robobrain-dex"),
    #     ("robobrain-dex/place_the_food_on_the_plate_purple_white_and_blue_plate", 1.0, "robobrain-dex"),
    #     ("robobrain-dex/place_the_food_on_the_plate_purple_white_blue_and_green_plate", 1.0, "robobrain-dex"),
    #     ("robobrain-dex/place_the_food_on_the_plate_white_and_purple_plate", 1.0, "robobrain-dex"),
    #     ("robobrain-dex/pour_a_glass_of_milk_black_ceramic_cup_white_ceramic_cup_red_ceramic_cup_and_glass_cup", 1.0, "robobrain-dex"),
    #     # ("robobrain-dex/pour_a_glass_of_milk_paper_cup_and_glass_cup", 1.0, "robobrain-dex"),
    #     ("robobrain-dex/pour_a_glass_of_milk_paper_cup_red_ceramic_cup_black_ceramic_cup_and_glass_cup", 1.0, "robobrain-dex"),
    #     ("robobrain-dex/pour_out_a_cup_of_tea", 1.0, "robobrain-dex"),
    #     ("robobrain-dex/prepare_a_cup_of_tea", 1.0, "robobrain-dex"),
    #     ("robobrain-dex/put_the_glasses_into_the_case_case_glasses", 1.0, "robobrain-dex"),
    #     ("robobrain-dex/put_the_glasses_into_the_case_glasses_case", 1.0, "robobrain-dex"),
    #     ("robobrain-dex/stacked_bowls_blue_and_pink", 1.0, "robobrain-dex"),
    #     ("robobrain-dex/twist_off_the_cap_Cestbon", 1.0, "robobrain-dex"),
    #     ("robobrain-dex/twist_off_the_cap_Eastern_Tree_Leaf", 1.0, "robobrain-dex"),
    #     ("robobrain-dex/twist_off_the_cap_Eastern_Tree_Leaf_and_tea_and_Ginseng_mulberry_drink_and_Strawberry_milk_drink", 1.0, "robobrain-dex"),
    #     ("robobrain-dex/twist_off_the_cap_Tea_and_Strawberry_milk_drink", 1.0, "robobrain-dex"),
    #     ("robobrain-dex/twist_on_the_cap", 1.0, "robobrain-dex"),
    ],
    "custom_dataset": [
        ("custom_dataset_name", 1.0, "custom_robot_config"),
    ],
    "custom_dataset_2": [
        ("custom_dataset_name_1", 1.0, "custom_robot_config"),
        ("custom_dataset_name_2", 1.0, "custom_robot_config"),
    ],
    "libero_10": [
        ("libero_10_no_noops_1.0.0_lerobot", 1.0, "libero_franka"),
    ],
    "libero_all": [
        ("libero_object_no_noops_1.0.0_lerobot", 1.0, "libero_franka"),
        ("libero_goal_no_noops_1.0.0_lerobot", 1.0, "libero_franka"),
        ("libero_spatial_no_noops_1.0.0_lerobot", 1.0, "libero_franka"),
        ("libero_10_no_noops_1.0.0_lerobot", 1.0, "libero_franka"),
                # ("libero_90_no_noops_lerobot", 1.0, "libero_franka"),
    ],
    "bridge": [
        ("bridge_orig_1.0.0_lerobot", 1.0, "oxe_bridge"),
    ],
    "bridge_rt_1": [
        ("bridge_orig_1.0.0_lerobot", 1.0, "oxe_bridge"),
        ("fractal20220817_data_0.1.0_lerobot", 1.0, "oxe_rt1"),
    ],

    "demo_sim_pick_place": [
        ("sim_pick_place", 1.0, "demo_sim_franka_delta_joints"),
    ],

    "custom_dataset": [
        ("custom_dataset_name", 1.0, "custom_robot_config"),
    ],
    "custom_dataset_2": [
        ("custom_dataset_name_1", 1.0, "custom_robot_config"),
        ("custom_dataset_name_2", 1.0, "custom_robot_config"),
    ],

    "fourier_gr1_unified_1000": [
        ("gr1_unified.PnPBottleToCabinetClose_GR1ArmsAndWaistFourierHands_1000", 1.0, "fourier_gr1_arms_waist"),
        ("gr1_unified.PnPCanToDrawerClose_GR1ArmsAndWaistFourierHands_1000", 1.0, "fourier_gr1_arms_waist"),
        ("gr1_unified.PnPCupToDrawerClose_GR1ArmsAndWaistFourierHands_1000", 1.0, "fourier_gr1_arms_waist"),
        ("gr1_unified.PnPMilkToMicrowaveClose_GR1ArmsAndWaistFourierHands_1000", 1.0, "fourier_gr1_arms_waist"),
        ("gr1_unified.PnPPotatoToMicrowaveClose_GR1ArmsAndWaistFourierHands_1000", 1.0, "fourier_gr1_arms_waist"),
        ("gr1_unified.PnPWineToCabinetClose_GR1ArmsAndWaistFourierHands_1000", 1.0, "fourier_gr1_arms_waist"),
        ("gr1_unified.PosttrainPnPNovelFromCuttingboardToBasketSplitA_GR1ArmsAndWaistFourierHands_1000", 1.0, "fourier_gr1_arms_waist"),
        ("gr1_unified.PosttrainPnPNovelFromCuttingboardToCardboardboxSplitA_GR1ArmsAndWaistFourierHands_1000", 1.0, "fourier_gr1_arms_waist"),
        ("gr1_unified.PosttrainPnPNovelFromCuttingboardToPanSplitA_GR1ArmsAndWaistFourierHands_1000", 1.0, "fourier_gr1_arms_waist"),
        ("gr1_unified.PosttrainPnPNovelFromCuttingboardToPotSplitA_GR1ArmsAndWaistFourierHands_1000", 1.0, "fourier_gr1_arms_waist"),
        ("gr1_unified.PosttrainPnPNovelFromCuttingboardToTieredbasketSplitA_GR1ArmsAndWaistFourierHands_1000", 1.0, "fourier_gr1_arms_waist"),
        ("gr1_unified.PosttrainPnPNovelFromPlacematToBasketSplitA_GR1ArmsAndWaistFourierHands_1000", 1.0, "fourier_gr1_arms_waist"),
        ("gr1_unified.PosttrainPnPNovelFromPlacematToBowlSplitA_GR1ArmsAndWaistFourierHands_1000", 1.0, "fourier_gr1_arms_waist"),
        ("gr1_unified.PosttrainPnPNovelFromPlacematToPlateSplitA_GR1ArmsAndWaistFourierHands_1000", 1.0, "fourier_gr1_arms_waist"),
        ("gr1_unified.PosttrainPnPNovelFromPlacematToTieredshelfSplitA_GR1ArmsAndWaistFourierHands_1000", 1.0, "fourier_gr1_arms_waist"),
        ("gr1_unified.PosttrainPnPNovelFromPlateToBowlSplitA_GR1ArmsAndWaistFourierHands_1000", 1.0, "fourier_gr1_arms_waist"),
        ("gr1_unified.PosttrainPnPNovelFromPlateToCardboardboxSplitA_GR1ArmsAndWaistFourierHands_1000", 1.0, "fourier_gr1_arms_waist"),
        ("gr1_unified.PosttrainPnPNovelFromPlateToPanSplitA_GR1ArmsAndWaistFourierHands_1000", 1.0, "fourier_gr1_arms_waist"),
        ("gr1_unified.PosttrainPnPNovelFromPlateToPlateSplitA_GR1ArmsAndWaistFourierHands_1000", 1.0, "fourier_gr1_arms_waist"),
        ("gr1_unified.PosttrainPnPNovelFromTrayToCardboardboxSplitA_GR1ArmsAndWaistFourierHands_1000", 1.0, "fourier_gr1_arms_waist"),
        ("gr1_unified.PosttrainPnPNovelFromTrayToPlateSplitA_GR1ArmsAndWaistFourierHands_1000", 1.0, "fourier_gr1_arms_waist"),
        ("gr1_unified.PosttrainPnPNovelFromTrayToPotSplitA_GR1ArmsAndWaistFourierHands_1000", 1.0, "fourier_gr1_arms_waist"),
        ("gr1_unified.PosttrainPnPNovelFromTrayToTieredbasketSplitA_GR1ArmsAndWaistFourierHands_1000", 1.0, "fourier_gr1_arms_waist"),
        ("gr1_unified.PosttrainPnPNovelFromTrayToTieredshelfSplitA_GR1ArmsAndWaistFourierHands_1000", 1.0, "fourier_gr1_arms_waist"),
    ],

    "BEHAVIOR_challenge": [
        ("BEHAVIOR_challenge", 1.0, "R1Pro"),
    ],


    "SO101_pick": [
        ("pick_dataset_name", 1.0, "SO101"),
    ],

    "arx_x5": [
        ("arx_x5", 1.0, "arx_x5"),
    ],

    "place_a2b_left": [
        ("place_a2b_left", 1.0, "robotwin"),
    ],
    "adjust_bottle": [
        ("adjust_bottle", 1.0, "robotwin"),
    ],
    "robotwin": [
        # ("adjust_bottle", 1.0, "robotwin"),
        ("beat_block_hammer", 1.0, "robotwin"),
        ("blocks_ranking_rgb", 1.0, "robotwin"),
        # ("blocks_ranking_size", 1.0, "robotwin"),
        # ("click_alarmclock", 1.0, "robotwin"),
        # ("click_bell", 1.0, "robotwin"),
        ("dump_bin_bigbin", 1.0, "robotwin"),
        # ("grab_roller", 1.0, "robotwin"),
        # ("handover_block", 1.0, "robotwin"),
        # ("handover_mic", 1.0, "robotwin"),
        # ("hanging_mug", 1.0, "robotwin"),
        # ("lift_pot", 1.0, "robotwin"),
        ("move_can_pot", 1.0, "robotwin"),
        ("move_pillbottle_pad", 1.0, "robotwin"),
        ("move_playingcard_away", 1.0, "robotwin"),
        # ("move_stapler_pad", 1.0, "robotwin"),
        # ("open_laptop", 1.0, "robotwin"),
        # ("open_microwave", 1.0, "robotwin"),
        # ("pick_diverse_bottles", 1.0, "robotwin"),
        # ("pick_dual_bottles", 1.0, "robotwin"),
        # ("place_a2b_left", 1.0, "robotwin"),
        # ("place_a2b_right", 1.0, "robotwin"),
        ("place_bread_basket", 1.0, "robotwin"),
        ("place_bread_skillet", 1.0, "robotwin"),
        # ("place_burger_fries", 1.0, "robotwin"),
        ("place_can_basket", 1.0, "robotwin"),
        # ("place_cans_plasticbox", 1.0, "robotwin"),
        # ("place_container_plate", 1.0, "robotwin"),
        # ("place_dual_shoes", 1.0, "robotwin"),
        ("place_empty_cup", 1.0, "robotwin"),
        # ("place_fan", 1.0, "robotwin"),
        # ("place_mouse_pad", 1.0, "robotwin"),
        # ("place_object_basket", 1.0, "robotwin"),
        # ("place_object_scale", 1.0, "robotwin"),
        # ("place_object_stand", 1.0, "robotwin"),
        # ("place_phone_stand", 1.0, "robotwin"),
        ("place_shoe", 1.0, "robotwin"),
        ("press_stapler", 1.0, "robotwin"),
        # ("put_bottles_dustbin", 1.0, "robotwin"),
        # ("put_object_cabinet", 1.0, "robotwin"),
        ("rotate_qrcode", 1.0, "robotwin"),
        # ("scan_object", 1.0, "robotwin"),
        # ("shake_bottle", 1.0, "robotwin"),
        # ("shake_bottle_horizontally", 1.0, "robotwin"),
        ("stack_blocks_three", 1.0, "robotwin"),
        # ("stack_blocks_two", 1.0, "robotwin"),
        ("stack_bowls_three", 1.0, "robotwin"),
        # ("stack_bowls_two", 1.0, "robotwin"),
        # ("stamp_seal", 1.0, "robotwin"),
        # ("turn_switch", 1.0, "robotwin"),
    ],

    "robotwin_task1": [
        ("adjust_bottle", 1.0, "robotwin"),
    ],
    "robotwin_task2": [
        ("place_a2b_left", 1.0, "robotwin"),
        ("place_a2b_right", 1.0, "robotwin"),
    ],

    "multi_robot": [
        ("LEROBOT_LIBERO_DATA/libero_10_no_noops_1.0.0_lerobot", 1.0, "libero_franka"),
        # ("OXE_LEROBOT_DATASET/bridge_orig_1.0.0_lerobot", 1.0, "oxe_bridge"),
    ],

    "agibot_world_multiimage": [
        ("agibot_world", 1.0, "agibot_world"),
    ],

    # Multi-image counterpart of `ego1`. All entries live under
    # /share/project/hotel/lerobot_multiimage_data_1fps/event/ and share the
    # agibot_world schema (state=8, action=7, single observation.images.image
    # stream, subtask_index / atomic_index event columns) — see ROBOT_TYPE_CONFIG_MAP
    # in data_config.py where each data_name maps to AgibotWorldMultiImageDataConfig().
    # 9 entries cover everything currently usable on disk. Skipped:
    #   - something_something_v2: only `videos/` exists, no `data/` or `meta/`
    "ego1_multiimage": [
        ("agibot_world", 1.0, "agibot_world"),
        ("Gen-EgoData", 1.0, "gen_egodata"),
        ("ego4d1", 1.0, "ego4d1"),
        ("egocentric10k", 1.0, "egocentric10k"),
        ("egodex", 1.0, "egodex_multiimage"),
        ("em_interaction", 1.0, "em_interaction"),
        ("epic_kitchens", 1.0, "epic_kitchens"),
        ("kinetics", 1.0, "kinetics"),
        ("hoi4d", 1.0, "hoi4d"),
    ],
}
