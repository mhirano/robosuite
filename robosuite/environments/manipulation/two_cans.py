"""
TwoCans環境: テーブル上に2つのCanを配置するカスタム環境.

Diffusion Policyの多峰性（マルチモーダル性）を評価するために、
ロボットが2つのターゲットのどちらかを選択する状況を作成する。
"""
from collections import OrderedDict

import numpy as np

import robosuite.utils.transform_utils as T
from robosuite.environments.manipulation.manipulation_env import ManipulationEnv
from robosuite.models.arenas import TableArena
from robosuite.models.objects import CanObject
from robosuite.models.tasks import ManipulationTask
from robosuite.utils.observables import Observable, sensor
from robosuite.utils.placement_samplers import SequentialCompositeSampler, UniformRandomSampler


class TwoCans(ManipulationEnv):
    """
    テーブル上に2つのCanを配置する環境.

    Diffusion Policyの多峰性評価用に設計されており、
    ロボットが2つのCanのどちらかをピックする状況を作成する。

    Args:
        robots (str or list of str): ロボット指定（例: "Panda"）
        env_configuration (str): ロボット配置設定
        controller_configs (str or list of dict): コントローラー設定
        gripper_types (str or list of str): グリッパータイプ
        initialization_noise (dict or list of dict): 初期化ノイズ設定
        table_full_size (3-tuple): テーブルサイズ (x, y, z)
        table_friction (3-tuple): テーブル摩擦係数
        use_camera_obs (bool): カメラ観測を使用
        use_object_obs (bool): オブジェクト観測を使用
        reward_scale (float): 報酬スケール
        reward_shaping (bool): 密な報酬を使用
        can1_pos (3-tuple or None): Can1の初期位置（Noneの場合はランダム）
        can2_pos (3-tuple or None): Can2の初期位置（Noneの場合はランダム）
        has_renderer (bool): オンスクリーンレンダラーを使用
        has_offscreen_renderer (bool): オフスクリーンレンダラーを使用
        render_camera (str): レンダリングカメラ名
        render_collision_mesh (bool): 衝突メッシュを表示
        render_visual_mesh (bool): ビジュアルメッシュを表示
        render_gpu_device_id (int): GPU ID
        control_freq (float): 制御周波数
        lite_physics (bool): 軽量物理計算
        horizon (int): エピソード長
        ignore_done (bool): doneを無視
        hard_reset (bool): ハードリセット
        camera_names (str or list of str): カメラ名
        camera_heights (int or list of int): カメラ高さ
        camera_widths (int or list of int): カメラ幅
        camera_depths (bool or list of bool): 深度を使用
        camera_segmentations: セグメンテーション設定
        renderer (str): レンダラー
        renderer_config (dict): レンダラー設定
    """

    def __init__(
        self,
        robots,
        env_configuration="default",
        controller_configs=None,
        gripper_types="default",
        initialization_noise="default",
        table_full_size=(0.8, 0.8, 0.05),
        table_friction=(1, 0.005, 0.0001),
        use_camera_obs=True,
        use_object_obs=True,
        reward_scale=1.0,
        reward_shaping=False,
        can1_pos=None,
        can2_pos=None,
        has_renderer=False,
        has_offscreen_renderer=True,
        render_camera="frontview",
        render_collision_mesh=False,
        render_visual_mesh=True,
        render_gpu_device_id=-1,
        control_freq=20,
        lite_physics=True,
        horizon=1000,
        ignore_done=False,
        hard_reset=True,
        camera_names="agentview",
        camera_heights=256,
        camera_widths=256,
        camera_depths=False,
        camera_segmentations=None,
        renderer="mjviewer",
        renderer_config=None,
    ):
        # テーブル設定
        self.table_full_size = table_full_size
        self.table_friction = table_friction
        self.table_offset = np.array((0, 0, 0.8))

        # Can位置設定
        self.can1_init_pos = can1_pos
        self.can2_init_pos = can2_pos

        # 報酬設定
        self.reward_scale = reward_scale
        self.reward_shaping = reward_shaping

        # オブジェクト観測
        self.use_object_obs = use_object_obs

        super().__init__(
            robots=robots,
            env_configuration=env_configuration,
            controller_configs=controller_configs,
            base_types="default",
            gripper_types=gripper_types,
            initialization_noise=initialization_noise,
            use_camera_obs=use_camera_obs,
            has_renderer=has_renderer,
            has_offscreen_renderer=has_offscreen_renderer,
            render_camera=render_camera,
            render_collision_mesh=render_collision_mesh,
            render_visual_mesh=render_visual_mesh,
            render_gpu_device_id=render_gpu_device_id,
            control_freq=control_freq,
            lite_physics=lite_physics,
            horizon=horizon,
            ignore_done=ignore_done,
            hard_reset=hard_reset,
            camera_names=camera_names,
            camera_heights=camera_heights,
            camera_widths=camera_widths,
            camera_depths=camera_depths,
            camera_segmentations=camera_segmentations,
            renderer=renderer,
            renderer_config=renderer_config,
        )

    def reward(self, action=None):
        """
        報酬関数.

        どちらかのCanに近づくと報酬を与える。

        Args:
            action: アクション（未使用）

        Returns:
            float: 報酬値
        """
        reward = 0.0

        # 各Canとの距離を計算
        can1_pos = self.sim.data.body_xpos[self.can1_body_id]
        can2_pos = self.sim.data.body_xpos[self.can2_body_id]

        gripper_site_pos = self.sim.data.site_xpos[self.robots[0].eef_site_id[self.robots[0].arms[0]]]

        dist_to_can1 = np.linalg.norm(gripper_site_pos - can1_pos)
        dist_to_can2 = np.linalg.norm(gripper_site_pos - can2_pos)

        # 最も近いCanへの距離で報酬
        min_dist = min(dist_to_can1, dist_to_can2)

        if self.reward_shaping:
            # 距離ベースの密な報酬
            reward = 1 - np.tanh(10.0 * min_dist)

        # どちらかのCanを掴んでいるかチェック
        if self._check_grasp_can1() or self._check_grasp_can2():
            reward = 1.0

        if self.reward_scale is not None:
            reward *= self.reward_scale

        return reward

    def _check_grasp_can1(self):
        """Can1を掴んでいるかチェック."""
        return self._check_grasp(
            gripper=self.robots[0].gripper[self.robots[0].arms[0]],
            object_geoms=self.can1.contact_geoms,
        )

    def _check_grasp_can2(self):
        """Can2を掴んでいるかチェック."""
        return self._check_grasp(
            gripper=self.robots[0].gripper[self.robots[0].arms[0]],
            object_geoms=self.can2.contact_geoms,
        )

    def _load_model(self):
        """モデルをロード."""
        super()._load_model()

        # ロボットのベース位置を設定
        xpos = self.robots[0].robot_model.base_xpos_offset["table"](self.table_full_size[0])
        self.robots[0].robot_model.set_base_xpos(xpos)

        # テーブルアリーナを作成
        mujoco_arena = TableArena(
            table_full_size=self.table_full_size,
            table_friction=self.table_friction,
            table_offset=self.table_offset,
        )
        mujoco_arena.set_origin([0, 0, 0])

        # 2つのCanオブジェクトを作成
        self.can1 = CanObject(name="Can1")
        self.can2 = CanObject(name="Can2")
        self.cans = [self.can1, self.can2]

        # タスクモデルを作成
        self.model = ManipulationTask(
            mujoco_arena=mujoco_arena,
            mujoco_robots=[robot.robot_model for robot in self.robots],
            mujoco_objects=self.cans,
        )

        # 配置初期化を設定
        self._get_placement_initializer()

    def _get_placement_initializer(self):
        """オブジェクト配置の初期化を設定."""
        self.placement_initializer = SequentialCompositeSampler(name="ObjectSampler")

        # テーブルサイズに基づいてサンプリング範囲を設定
        table_x_half = self.table_full_size[0] / 2 - 0.05
        table_y_half = self.table_full_size[1] / 2 - 0.05

        # Can1の配置（左側）
        if self.can1_init_pos is not None:
            # 固定位置
            can1_x = self.can1_init_pos[0] - self.table_offset[0]
            can1_y = self.can1_init_pos[1] - self.table_offset[1]
            self.placement_initializer.append_sampler(
                sampler=UniformRandomSampler(
                    name="Can1Sampler",
                    mujoco_objects=self.can1,
                    x_range=[can1_x, can1_x],
                    y_range=[can1_y, can1_y],
                    rotation=0.0,
                    rotation_axis="z",
                    ensure_object_boundary_in_range=False,
                    ensure_valid_placement=True,
                    reference_pos=self.table_offset,
                    z_offset=0.02,
                )
            )
        else:
            # 左側にランダム配置
            self.placement_initializer.append_sampler(
                sampler=UniformRandomSampler(
                    name="Can1Sampler",
                    mujoco_objects=self.can1,
                    x_range=[-table_x_half, -0.05],
                    y_range=[-table_y_half, table_y_half],
                    rotation=(-np.pi / 4, np.pi / 4),
                    rotation_axis="z",
                    ensure_object_boundary_in_range=True,
                    ensure_valid_placement=True,
                    reference_pos=self.table_offset,
                    z_offset=0.02,
                )
            )

        # Can2の配置（右側）
        if self.can2_init_pos is not None:
            # 固定位置
            can2_x = self.can2_init_pos[0] - self.table_offset[0]
            can2_y = self.can2_init_pos[1] - self.table_offset[1]
            self.placement_initializer.append_sampler(
                sampler=UniformRandomSampler(
                    name="Can2Sampler",
                    mujoco_objects=self.can2,
                    x_range=[can2_x, can2_x],
                    y_range=[can2_y, can2_y],
                    rotation=0.0,
                    rotation_axis="z",
                    ensure_object_boundary_in_range=False,
                    ensure_valid_placement=True,
                    reference_pos=self.table_offset,
                    z_offset=0.02,
                )
            )
        else:
            # 右側にランダム配置
            self.placement_initializer.append_sampler(
                sampler=UniformRandomSampler(
                    name="Can2Sampler",
                    mujoco_objects=self.can2,
                    x_range=[0.05, table_x_half],
                    y_range=[-table_y_half, table_y_half],
                    rotation=(-np.pi / 4, np.pi / 4),
                    rotation_axis="z",
                    ensure_object_boundary_in_range=True,
                    ensure_valid_placement=True,
                    reference_pos=self.table_offset,
                    z_offset=0.02,
                )
            )

    def _setup_references(self):
        """シミュレーション参照を設定."""
        super()._setup_references()

        # Canのボディとジオメトリへの参照
        self.can1_body_id = self.sim.model.body_name2id(self.can1.root_body)
        self.can2_body_id = self.sim.model.body_name2id(self.can2.root_body)

        # obj_body_id辞書を作成（互換性のため）
        self.obj_body_id = {
            "Can1": self.can1_body_id,
            "Can2": self.can2_body_id,
        }

    def _setup_observables(self):
        """観測を設定."""
        observables = super()._setup_observables()

        if self.use_object_obs:
            modality = "object"

            # Can1の位置
            @sensor(modality=modality)
            def can1_pos(obs_cache):
                return np.array(self.sim.data.body_xpos[self.can1_body_id])

            # Can1のクォータニオン
            @sensor(modality=modality)
            def can1_quat(obs_cache):
                return T.convert_quat(self.sim.data.body_xquat[self.can1_body_id], to="xyzw")

            # Can2の位置
            @sensor(modality=modality)
            def can2_pos(obs_cache):
                return np.array(self.sim.data.body_xpos[self.can2_body_id])

            # Can2のクォータニオン
            @sensor(modality=modality)
            def can2_quat(obs_cache):
                return T.convert_quat(self.sim.data.body_xquat[self.can2_body_id], to="xyzw")

            # グリッパーからCan1への相対位置
            @sensor(modality=modality)
            def gripper_to_can1(obs_cache):
                return (
                    obs_cache["can1_pos"] - obs_cache[f"{self.robots[0].robot_model.naming_prefix}eef_pos"]
                    if "can1_pos" in obs_cache and f"{self.robots[0].robot_model.naming_prefix}eef_pos" in obs_cache
                    else np.zeros(3)
                )

            # グリッパーからCan2への相対位置
            @sensor(modality=modality)
            def gripper_to_can2(obs_cache):
                return (
                    obs_cache["can2_pos"] - obs_cache[f"{self.robots[0].robot_model.naming_prefix}eef_pos"]
                    if "can2_pos" in obs_cache and f"{self.robots[0].robot_model.naming_prefix}eef_pos" in obs_cache
                    else np.zeros(3)
                )

            sensors = [can1_pos, can1_quat, can2_pos, can2_quat, gripper_to_can1, gripper_to_can2]
            names = [s.__name__ for s in sensors]

            for name, s in zip(names, sensors):
                observables[name] = Observable(
                    name=name,
                    sensor=s,
                    sampling_rate=self.control_freq,
                )

        return observables

    def _reset_internal(self):
        """内部状態をリセット."""
        super()._reset_internal()

        # 決定論的リセットでない場合、配置をサンプリング
        if not self.deterministic_reset:
            object_placements = self.placement_initializer.sample()

            for obj_pos, obj_quat, obj in object_placements.values():
                self.sim.data.set_joint_qpos(
                    obj.joints[0],
                    np.concatenate([np.array(obj_pos), np.array(obj_quat)])
                )

    def _check_success(self):
        """
        タスク成功をチェック.

        どちらかのCanを掴んでいれば成功。
        """
        return self._check_grasp_can1() or self._check_grasp_can2()

    def visualize(self, vis_settings):
        """可視化設定."""
        super().visualize(vis_settings=vis_settings)

        if vis_settings.get("grippers", False):
            # 最も近いCanへの距離で色を変更
            can1_pos = self.sim.data.body_xpos[self.can1_body_id]
            can2_pos = self.sim.data.body_xpos[self.can2_body_id]

            arm = self.robots[0].arms[0]
            gripper_pos = self.sim.data.site_xpos[self.robots[0].eef_site_id[arm]]

            dist1 = np.linalg.norm(gripper_pos - can1_pos)
            dist2 = np.linalg.norm(gripper_pos - can2_pos)

            if dist1 < dist2:
                self._visualize_gripper_to_target(
                    gripper=self.robots[0].gripper[arm],
                    target=self.can1.root_body,
                    target_type="body",
                )
            else:
                self._visualize_gripper_to_target(
                    gripper=self.robots[0].gripper[arm],
                    target=self.can2.root_body,
                    target_type="body",
                )
