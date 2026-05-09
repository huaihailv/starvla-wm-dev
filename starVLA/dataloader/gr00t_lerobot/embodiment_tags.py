# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from enum import Enum


class EmbodimentTag(Enum):
    GR1 = "gr1"
    """
    The GR1 dataset.
    """

    OXE_DROID = "oxe_droid"
    """
    The OxE Droid dataset.
    """

    OXE_BRIDGE = "oxe_bridge"
    """
    The OxE Bridge dataset.
    """

    OXE_RT1 = "oxe_rt1"
    """
    The OxE RT-1 dataset.
    """

    AGIBOT_GENIE1 = "agibot_genie1"
    """
    The AgiBot Genie-1 with gripper dataset.
    """

    NEW_EMBODIMENT = "new_embodiment"
    """
    Any new embodiment for finetuning.
    """

    FRANKA = 'franka'
    """
    The Franka Emika Panda robot.
    """

    EGO_EGOEXO = "ego_egoexo"
    """
    EgoExoLearn-style LeRobot ego mixture slot (distinct tag so mixture merge sees one video layout per group).
    """

    EGO_GEN = "ego_gen"
    """
    GenEgoData-style LeRobot ego mixture slot.
    """

    EGO_EGODEX = "ego_egodex"
    """
    egodex_1fps-style LeRobot ego mixture slot.
    """

    EGO_EGOEXO_1FPS = "ego_egoexo_1fps"
    EGO_GEN_0_30_S_NEXTQA = "ego_gen_0_30_s_nextqa"
    EGO_GEN_0_30_S_NEXTQA_ALT = "ego_gen_0_30_s_NextQA"
    EGO_GEN_0_30_S_ACADEMIC_V0_1 = "ego_gen_0_30_s_academic_v0_1"
    EGO_GEN_0_30_S_ACTIVITYNETQA = "ego_gen_0_30_s_activitynetqa"
    EGO_GEN_0_30_S_YOUTUBE_V0_1 = "ego_gen_0_30_s_youtube_v0_1"
    EGO_GEN_1_2_M_ACADEMIC_V0_1 = "ego_gen_1_2_m_academic_v0_1"
    EGO_GEN_1_2_M_ACTIVITYNETQA = "ego_gen_1_2_m_activitynetqa"
    EGO_GEN_1_2_M_NEXTQA = "ego_gen_1_2_m_nextqa"
    EGO_GEN_1_2_M_YOUTUBE_V0_1 = "ego_gen_1_2_m_youtube_v0_1"
    EGO_GEN_2_3_M_ACADEMIC_V0_1 = "ego_gen_2_3_m_academic_v0_1"
    EGO_GEN_2_3_M_ACTIVITYNETQA = "ego_gen_2_3_m_activitynetqa"
    EGO_GEN_2_3_M_NEXTQA = "ego_gen_2_3_m_nextqa"
    EGO_GEN_2_3_M_YOUTUBE_V0_1 = "ego_gen_2_3_m_youtube_v0_1"
    EGO_GEN_30_60_S_ACADEMIC_V0_1 = "ego_gen_30_60_s_academic_v0_1"
    EGO_GEN_30_60_S_ACTIVITYNETQA = "ego_gen_30_60_s_activitynetqa"
    EGO_GEN_30_60_S_NEXTQA = "ego_gen_30_60_s_nextqa"
    EGO_GEN_30_60_S_YOUTUBE_V0_1 = "ego_gen_30_60_s_youtube_v0_1"
    EGO_EGODEX_1FPS_BAD = "ego_egodex_1fps_bad"
    EGO_EGODEX_1FPS_REFRESHED = "ego_egodex_1fps_refreshed"
    EGO_ROBOBRAIN_DEX = "ego_robobrain_dex"
    EGO_ROBOBRAIN_DEX_ALT = "ego_robobrain_dex_alt"

    # Multi-image ego variants (per-frame JPEG layout under
    # /share/project/hotel/lerobot_multiimage_data_1fps/event/). All share the
    # agibot_world schema (state=8, action=7, single image stream) and reuse
    # the EGO_GEN action-expert projector slot.
    EGO_4D1_MULTIIMAGE = "ego_4d1_multiimage"
    EGOCENTRIC10K_MULTIIMAGE = "egocentric10k_multiimage"
    EM_INTERACTION_MULTIIMAGE = "em_interaction_multiimage"
    EPIC_KITCHENS_MULTIIMAGE = "epic_kitchens_multiimage"
    KINETICS_MULTIIMAGE = "kinetics_multiimage"
    HOI4D_MULTIIMAGE = "hoi4d_multiimage"

# Embodiment tag string: to projector index in the Action Expert Module
EMBODIMENT_TAG_MAPPING = {
    EmbodimentTag.NEW_EMBODIMENT.value: 31,
    EmbodimentTag.OXE_DROID.value: 17,
    EmbodimentTag.OXE_BRIDGE.value: 18,
    EmbodimentTag.OXE_RT1.value: 19,
    EmbodimentTag.AGIBOT_GENIE1.value: 26,
    EmbodimentTag.GR1.value: 24,
    EmbodimentTag.FRANKA.value: 25,
    EmbodimentTag.EGO_EGOEXO.value: 27,
    EmbodimentTag.EGO_GEN.value: 28,
    EmbodimentTag.EGO_EGODEX.value: 29,
    EmbodimentTag.EGO_EGOEXO_1FPS.value: 27,
    EmbodimentTag.EGO_GEN_0_30_S_NEXTQA.value: 28,
    EmbodimentTag.EGO_GEN_0_30_S_NEXTQA_ALT.value: 28,
    EmbodimentTag.EGO_GEN_0_30_S_ACADEMIC_V0_1.value: 28,
    EmbodimentTag.EGO_GEN_0_30_S_ACTIVITYNETQA.value: 28,
    EmbodimentTag.EGO_GEN_0_30_S_YOUTUBE_V0_1.value: 28,
    EmbodimentTag.EGO_GEN_1_2_M_ACADEMIC_V0_1.value: 28,
    EmbodimentTag.EGO_GEN_1_2_M_ACTIVITYNETQA.value: 28,
    EmbodimentTag.EGO_GEN_1_2_M_NEXTQA.value: 28,
    EmbodimentTag.EGO_GEN_1_2_M_YOUTUBE_V0_1.value: 28,
    EmbodimentTag.EGO_GEN_2_3_M_ACADEMIC_V0_1.value: 28,
    EmbodimentTag.EGO_GEN_2_3_M_ACTIVITYNETQA.value: 28,
    EmbodimentTag.EGO_GEN_2_3_M_NEXTQA.value: 28,
    EmbodimentTag.EGO_GEN_2_3_M_YOUTUBE_V0_1.value: 28,
    EmbodimentTag.EGO_GEN_30_60_S_ACADEMIC_V0_1.value: 28,
    EmbodimentTag.EGO_GEN_30_60_S_ACTIVITYNETQA.value: 28,
    EmbodimentTag.EGO_GEN_30_60_S_NEXTQA.value: 28,
    EmbodimentTag.EGO_GEN_30_60_S_YOUTUBE_V0_1.value: 28,
    EmbodimentTag.EGO_EGODEX_1FPS_BAD.value: 29,
    EmbodimentTag.EGO_EGODEX_1FPS_REFRESHED.value: 29,
    EmbodimentTag.EGO_ROBOBRAIN_DEX.value: 29,
    EmbodimentTag.EGO_ROBOBRAIN_DEX_ALT.value: 29,
    # Multi-image ego variants share the EGO_GEN projector slot (28) since
    # they have identical 8-dim state / 7-dim action placeholders.
    EmbodimentTag.EGO_4D1_MULTIIMAGE.value: 28,
    EmbodimentTag.EGOCENTRIC10K_MULTIIMAGE.value: 28,
    EmbodimentTag.EM_INTERACTION_MULTIIMAGE.value: 28,
    EmbodimentTag.EPIC_KITCHENS_MULTIIMAGE.value: 28,
    EmbodimentTag.KINETICS_MULTIIMAGE.value: 28,
    EmbodimentTag.HOI4D_MULTIIMAGE.value: 28,
}

# Robot type to embodiment tag mapping
ROBOT_TYPE_TO_EMBODIMENT_TAG = {
    "libero_franka": EmbodimentTag.FRANKA,
    "oxe_droid": EmbodimentTag.OXE_DROID,
    "oxe_bridge": EmbodimentTag.OXE_BRIDGE,
    "oxe_rt1": EmbodimentTag.OXE_RT1,
    "demo_sim_franka_delta_joints": EmbodimentTag.FRANKA,
    "custom_robot_config": EmbodimentTag.NEW_EMBODIMENT,
    "fourier_gr1_arms_waist": EmbodimentTag.GR1,
    "ego_data_egoexo": EmbodimentTag.EGO_EGOEXO,
    "ego_data_egoexo_1fps": EmbodimentTag.EGO_EGOEXO_1FPS,
    "ego_data_gen": EmbodimentTag.EGO_GEN,
    "ego_data_0_30_s_nextqa": EmbodimentTag.EGO_GEN_0_30_S_NEXTQA,
    "ego_data_0_30_s_NextQA": EmbodimentTag.EGO_GEN_0_30_S_NEXTQA_ALT,
    "ego_data_0_30_s_academic_v0_1": EmbodimentTag.EGO_GEN_0_30_S_ACADEMIC_V0_1,
    "ego_data_0_30_s_activitynetqa": EmbodimentTag.EGO_GEN_0_30_S_ACTIVITYNETQA,
    "ego_data_0_30_s_youtube_v0_1": EmbodimentTag.EGO_GEN_0_30_S_YOUTUBE_V0_1,
    "ego_data_1_2_m_academic_v0_1": EmbodimentTag.EGO_GEN_1_2_M_ACADEMIC_V0_1,
    "ego_data_1_2_m_activitynetqa": EmbodimentTag.EGO_GEN_1_2_M_ACTIVITYNETQA,
    "ego_data_1_2_m_nextqa": EmbodimentTag.EGO_GEN_1_2_M_NEXTQA,
    "ego_data_1_2_m_youtube_v0_1": EmbodimentTag.EGO_GEN_1_2_M_YOUTUBE_V0_1,
    "ego_data_2_3_m_academic_v0_1": EmbodimentTag.EGO_GEN_2_3_M_ACADEMIC_V0_1,
    "ego_data_2_3_m_activitynetqa": EmbodimentTag.EGO_GEN_2_3_M_ACTIVITYNETQA,
    "ego_data_2_3_m_nextqa": EmbodimentTag.EGO_GEN_2_3_M_NEXTQA,
    "ego_data_2_3_m_youtube_v0_1": EmbodimentTag.EGO_GEN_2_3_M_YOUTUBE_V0_1,
    "ego_data_30_60_s_academic_v0_1": EmbodimentTag.EGO_GEN_30_60_S_ACADEMIC_V0_1,
    "ego_data_30_60_s_activitynetqa": EmbodimentTag.EGO_GEN_30_60_S_ACTIVITYNETQA,
    "ego_data_30_60_s_nextqa": EmbodimentTag.EGO_GEN_30_60_S_NEXTQA,
    "ego_data_30_60_s_youtube_v0_1": EmbodimentTag.EGO_GEN_30_60_S_YOUTUBE_V0_1,
    "ego_data_egodex": EmbodimentTag.EGO_EGODEX,
    "ego_data_egodex_1fps_bad": EmbodimentTag.EGO_EGODEX_1FPS_BAD,
    "egodex_1fps_refreshed": EmbodimentTag.EGO_EGODEX_1FPS_REFRESHED,
    "ego_data_robobrain_dex": EmbodimentTag.EGO_ROBOBRAIN_DEX,
    "robobrain-dex": EmbodimentTag.EGO_ROBOBRAIN_DEX_ALT,
    "agibot_world": EmbodimentTag.AGIBOT_GENIE1,
    # Multi-image ego datasets at /share/project/hotel/lerobot_multiimage_data_1fps/event.
    # Schema (state=8, action=7, single image, subtask/atomic indices) is identical
    # to agibot_world, so they all share AgibotWorldMultiImageDataConfig in
    # data_config.py. Tags below either reuse existing video-side tags (when the
    # source data overlaps with ego1) or use new multi-image-suffixed tags.
    "gen_egodata": EmbodimentTag.EGO_GEN,
    "egodex_multiimage": EmbodimentTag.EGO_EGODEX_1FPS_REFRESHED,
    "ego4d1": EmbodimentTag.EGO_4D1_MULTIIMAGE,
    "egocentric10k": EmbodimentTag.EGOCENTRIC10K_MULTIIMAGE,
    "em_interaction": EmbodimentTag.EM_INTERACTION_MULTIIMAGE,
    "epic_kitchens": EmbodimentTag.EPIC_KITCHENS_MULTIIMAGE,
    "kinetics": EmbodimentTag.KINETICS_MULTIIMAGE,
    "hoi4d": EmbodimentTag.HOI4D_MULTIIMAGE,
}
