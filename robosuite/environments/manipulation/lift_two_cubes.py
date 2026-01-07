"""
LiftTwoCubes環境.

Lift環境をベースに、テーブル上に2つの箱（cube）を配置する環境。
Diffusion Policyの多峰性（マルチモーダル性）を評価するために、
ロボットが2つのcubeのどちらかを選択する状況を作成する。
"""
from collections import OrderedDict

import numpy as np

from robosuite.environments.manipulation.manipulation_env import ManipulationEnv
from robosuite.models.arenas import TableArena
from robosuite.models.objects import BoxObject
from robosuite.models.tasks import ManipulationTask
from robosuite.utils.mjcf_utils import CustomMaterial
from robosuite.utils.observables import Observable, sensor
from robosuite.utils.placement_samplers import SequentialCompositeSampler, UniformRandomSampler
from robosuite.utils.transform_utils import convert_quat


class LiftTwoCubes(ManipulationEnv):
    """
    テーブル上に2つのCubeを配置するLift環境.

    Diffusion Policyの多峰性評価用に設計されており、
    ロボットが2つのCubeのどちらかをリフトする状況を作成する。

    Args:
        robots (str or list of str): ロボット指定（例: "Panda"）
        cube1_x_range (tuple): Cube1のX座標範囲 (default: (-0.15, -0.10))
        cube1_y_range (tuple): Cube1のY座標範囲 (default: (-0.02, 0.02))
        cube2_x_range (tuple): Cube2のX座標範囲 (default: (0.10, 0.15))
        cube2_y_range (tuple): Cube2のY座標範囲 (default: (-0.02, 0.02))
        **kwargs: ManipulationEnvに渡す追加引数
    """

    def __init__(
        self,
        robots,
        env_configuration="default",
        controller_configs=None,
        gripper_types="default",
        initialization_noise="default",
        table_full_size=(0.8, 0.8, 0.05),
        table_friction=(1.0, 5e-3, 1e-4),
        use_camera_obs=True,
        use_object_obs=True,
        reward_scale=1.0,
        reward_shaping=False,
        cube1_x_range=(-0.15, -0.10),
        cube1_y_range=(-0.02, 0.02),
        cube2_x_range=(0.10, 0.15),
        cube2_y_range=(-0.02, 0.02),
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

        # 報酬設定
        self.reward_scale = reward_scale
        self.reward_shaping = reward_shaping

        # オブジェクト観測
        self.use_object_obs = use_object_obs

        # Cube配置範囲を保存
        self.cube1_x_range = cube1_x_range
        self.cube1_y_range = cube1_y_range
        self.cube2_x_range = cube2_x_range
        self.cube2_y_range = cube2_y_range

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

        どちらかのcubeがリフトされたら報酬を与える。

        Args:
            action (np array): [未使用]

        Returns:
            float: 報酬値
        """
        reward = 0.0

        # どちらかのcubeがリフトされたかチェック
        if self._check_success():
            reward = 2.25

        # シェーピング報酬
        elif self.reward_shaping:
            # 最も近いcubeへの距離に基づく報酬
            dist1 = self._gripper_to_target(
                gripper=self.robots[0].gripper,
                target=self.cube1.root_body,
                target_type="body",
                return_distance=True,
            )
            dist2 = self._gripper_to_target(
                gripper=self.robots[0].gripper,
                target=self.cube2.root_body,
                target_type="body",
                return_distance=True,
            )
            min_dist = min(dist1, dist2)
            reaching_reward = 1 - np.tanh(10.0 * min_dist)
            reward += reaching_reward

            # どちらかのcubeを把持しているかチェック
            if self._check_grasp(gripper=self.robots[0].gripper, object_geoms=self.cube1):
                reward += 0.25
            elif self._check_grasp(gripper=self.robots[0].gripper, object_geoms=self.cube2):
                reward += 0.25

        # スケーリング
        if self.reward_scale is not None:
            reward *= self.reward_scale / 2.25

        return reward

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

        # マテリアル設定
        tex_attrib = {
            "type": "cube",
        }
        mat_attrib = {
            "texrepeat": "1 1",
            "specular": "0.4",
            "shininess": "0.1",
        }
        redwood = CustomMaterial(
            texture="WoodRed",
            tex_name="redwood",
            mat_name="redwood_mat",
            tex_attrib=tex_attrib,
            mat_attrib=mat_attrib,
        )
        bluewood = CustomMaterial(
            texture="WoodBlue",
            tex_name="bluewood",
            mat_name="bluewood_mat",
            tex_attrib=tex_attrib,
            mat_attrib=mat_attrib,
        )

        # 2つのCubeを作成
        self.cube1 = BoxObject(
            name="Cube1",
            size_min=[0.020, 0.020, 0.020],
            size_max=[0.022, 0.022, 0.022],
            rgba=[1, 0, 0, 1],
            material=redwood,
        )
        self.cube2 = BoxObject(
            name="Cube2",
            size_min=[0.020, 0.020, 0.020],
            size_max=[0.022, 0.022, 0.022],
            rgba=[0, 0, 1, 1],
            material=bluewood,
        )

        self.cubes = [self.cube1, self.cube2]

        # 配置サンプラーを設定
        self.placement_initializer = SequentialCompositeSampler(name="ObjectSampler")

        # Cube1のサンプラー（左側）
        self.placement_initializer.append_sampler(
            sampler=UniformRandomSampler(
                name="Cube1Sampler",
                mujoco_objects=self.cube1,
                x_range=self.cube1_x_range,
                y_range=self.cube1_y_range,
                rotation=None,
                ensure_object_boundary_in_range=False,
                ensure_valid_placement=True,
                reference_pos=self.table_offset,
                z_offset=0.01,
            )
        )

        # Cube2のサンプラー（右側）
        self.placement_initializer.append_sampler(
            sampler=UniformRandomSampler(
                name="Cube2Sampler",
                mujoco_objects=self.cube2,
                x_range=self.cube2_x_range,
                y_range=self.cube2_y_range,
                rotation=None,
                ensure_object_boundary_in_range=False,
                ensure_valid_placement=True,
                reference_pos=self.table_offset,
                z_offset=0.01,
            )
        )

        # タスクモデルを作成
        self.model = ManipulationTask(
            mujoco_arena=mujoco_arena,
            mujoco_robots=[robot.robot_model for robot in self.robots],
            mujoco_objects=self.cubes,
        )

    def _setup_references(self):
        """オブジェクト参照を設定."""
        super()._setup_references()

        # Cubeのボディ参照
        self.cube1_body_id = self.sim.model.body_name2id(self.cube1.root_body)
        self.cube2_body_id = self.sim.model.body_name2id(self.cube2.root_body)

        # obj_body_idを設定（可視化スクリプト用）
        self.obj_body_id = {
            "Cube1": self.cube1_body_id,
            "Cube2": self.cube2_body_id,
        }

    def _setup_observables(self):
        """観測可能な変数を設定."""
        observables = super()._setup_observables()

        if self.use_object_obs:
            modality = "object"

            # Cube1の位置と姿勢
            @sensor(modality=modality)
            def cube1_pos(obs_cache):
                return np.array(self.sim.data.body_xpos[self.cube1_body_id])

            @sensor(modality=modality)
            def cube1_quat(obs_cache):
                return convert_quat(np.array(self.sim.data.body_xquat[self.cube1_body_id]), to="xyzw")

            # Cube2の位置と姿勢
            @sensor(modality=modality)
            def cube2_pos(obs_cache):
                return np.array(self.sim.data.body_xpos[self.cube2_body_id])

            @sensor(modality=modality)
            def cube2_quat(obs_cache):
                return convert_quat(np.array(self.sim.data.body_xquat[self.cube2_body_id]), to="xyzw")

            sensors = [cube1_pos, cube1_quat, cube2_pos, cube2_quat]

            arm_prefixes = self._get_arm_prefixes(self.robots[0], include_robot_name=False)
            full_prefixes = self._get_arm_prefixes(self.robots[0])

            # グリッパーからcubeへの距離センサー
            sensors += [
                self._get_obj_eef_sensor(full_pf, "cube1_pos", f"{arm_pf}gripper_to_cube1_pos", modality)
                for arm_pf, full_pf in zip(arm_prefixes, full_prefixes)
            ]
            sensors += [
                self._get_obj_eef_sensor(full_pf, "cube2_pos", f"{arm_pf}gripper_to_cube2_pos", modality)
                for arm_pf, full_pf in zip(arm_prefixes, full_prefixes)
            ]

            names = [s.__name__ for s in sensors]

            for name, s in zip(names, sensors):
                observables[name] = Observable(
                    name=name,
                    sensor=s,
                    sampling_rate=self.control_freq,
                )

        return observables

    def _reset_internal(self):
        """シミュレーション内部状態をリセット."""
        super()._reset_internal()

        # オブジェクト配置のサンプリング
        if not self.deterministic_reset:
            object_placements = self.placement_initializer.sample()

            for obj_pos, obj_quat, obj in object_placements.values():
                self.sim.data.set_joint_qpos(
                    obj.joints[0],
                    np.concatenate([np.array(obj_pos), np.array(obj_quat)])
                )

    def visualize(self, vis_settings):
        """可視化設定."""
        super().visualize(vis_settings=vis_settings)

        if vis_settings["grippers"]:
            # 最も近いcubeに対して可視化
            dist1 = self._gripper_to_target(
                gripper=self.robots[0].gripper,
                target=self.cube1.root_body,
                target_type="body",
                return_distance=True,
            )
            dist2 = self._gripper_to_target(
                gripper=self.robots[0].gripper,
                target=self.cube2.root_body,
                target_type="body",
                return_distance=True,
            )

            if dist1 < dist2:
                self._visualize_gripper_to_target(
                    gripper=self.robots[0].gripper, target=self.cube1
                )
            else:
                self._visualize_gripper_to_target(
                    gripper=self.robots[0].gripper, target=self.cube2
                )

    def _check_success(self):
        """
        どちらかのcubeがリフトされたかチェック.

        Returns:
            bool: どちらかのcubeがリフトされていればTrue
        """
        cube1_height = self.sim.data.body_xpos[self.cube1_body_id][2]
        cube2_height = self.sim.data.body_xpos[self.cube2_body_id][2]
        table_height = self.model.mujoco_arena.table_offset[2]

        # どちらかのcubeがテーブルより上にあれば成功
        return cube1_height > table_height + 0.04 or cube2_height > table_height + 0.04

    @property
    def _get_cube_positions(self):
        """
        2つのCubeの現在位置を取得.

        Returns:
            dict: Cube名と位置の辞書
        """
        return {
            "Cube1": self.sim.data.body_xpos[self.cube1_body_id].copy(),
            "Cube2": self.sim.data.body_xpos[self.cube2_body_id].copy(),
        }
