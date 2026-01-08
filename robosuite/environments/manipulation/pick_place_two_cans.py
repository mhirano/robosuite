"""
PickPlaceTwoCans環境.

PickPlace環境をベースに、2つのCanのみを配置する環境。
Diffusion Policyの多峰性（マルチモーダル性）を評価するために、
ロボットが2つのCanのどちらかを選択する状況を作成する。
"""
from collections import OrderedDict

import numpy as np

from robosuite.environments.manipulation.pick_place import PickPlace
from robosuite.models.objects import CanObject
from robosuite.utils.placement_samplers import SequentialCompositeSampler, UniformRandomSampler


class PickPlaceTwoCans(PickPlace):
    """
    PickPlace環境を継承し、2つのCanのみを配置する環境.

    Diffusion Policyの多峰性評価用に設計されており、
    ロボットが2つのCanのどちらかをピックする状況を作成する。

    Args:
        robots (str or list of str): ロボット指定（例: "Panda"）
        can1_x_range (tuple): Can1のX座標範囲 (default: (-0.15, -0.05))
        can1_y_range (tuple): Can1のY座標範囲 (default: (-0.05, 0.05))
        can2_x_range (tuple): Can2のX座標範囲 (default: (0.05, 0.15))
        can2_y_range (tuple): Can2のY座標範囲 (default: (-0.05, 0.05))
        **kwargs: PickPlaceに渡す追加引数
    """

    def __init__(
        self,
        robots,
        can1_x_range=(-0.25, -0.15),
        can1_y_range=(-0.05, 0.05),
        can2_x_range=(-0.05, 0.05),
        can2_y_range=(-0.05, 0.05),
        **kwargs,
    ):
        # Can配置範囲を保存
        self.can1_x_range = can1_x_range
        self.can1_y_range = can1_y_range
        self.can2_x_range = can2_x_range
        self.can2_y_range = can2_y_range

        # single_object_mode=0で全オブジェクトモード
        # 後で不要なオブジェクトを除外する
        super().__init__(
            robots=robots,
            single_object_mode=0,
            **kwargs,
        )

    def _construct_objects(self):
        """
        2つのCanオブジェクトのみを作成.
        """
        self.objects = []
        # Can1とCan2を作成
        self.can1 = CanObject(name="Can1")
        self.can2 = CanObject(name="Can2")
        self.objects = [self.can1, self.can2]

        # 親クラスが期待するobj_namesを更新
        self.obj_names = ["Can1", "Can2"]

    def _construct_visual_objects(self):
        """
        VisualObjectは作成しない（bin2に配置するターゲット表示用だが、今回は不要）.
        """
        self.visual_objects = []

    def _get_placement_initializer(self):
        """
        2つのCanを別々の領域に配置するためのサンプラーを設定.
        """
        self.placement_initializer = SequentialCompositeSampler(name="ObjectSampler")

        # Can1のサンプラー（左側）
        self.placement_initializer.append_sampler(
            sampler=UniformRandomSampler(
                name="Can1Sampler",
                mujoco_objects=self.can1,
                x_range=self.can1_x_range,
                y_range=self.can1_y_range,
                rotation=self.z_rotation,
                rotation_axis="z",
                ensure_object_boundary_in_range=True,
                ensure_valid_placement=True,
                reference_pos=self.bin1_pos,
                z_offset=self.z_offset,
            )
        )

        # Can2のサンプラー（右側）
        self.placement_initializer.append_sampler(
            sampler=UniformRandomSampler(
                name="Can2Sampler",
                mujoco_objects=self.can2,
                x_range=self.can2_x_range,
                y_range=self.can2_y_range,
                rotation=self.z_rotation,
                rotation_axis="z",
                ensure_object_boundary_in_range=True,
                ensure_valid_placement=True,
                reference_pos=self.bin1_pos,
                z_offset=self.z_offset,
            )
        )

    def _setup_references(self):
        """
        オブジェクト参照を設定.
        """
        super()._setup_references()

        # 2つのCanに対応するようにobjects_in_binsを初期化
        self.objects_in_bins = np.zeros(len(self.objects))

        # target_bin_placementsも2つのCanに対応
        self.target_bin_placements = np.zeros((len(self.objects), 3))
        for i, obj in enumerate(self.objects):
            # 各Canのターゲット位置をbin2内に設定
            bin_x = self.bin2_pos[0] + (i - 0.5) * self.bin_size[0] / 2
            bin_y = self.bin2_pos[1]
            self.target_bin_placements[i, :] = [bin_x, bin_y, self.bin2_pos[2]]

    def _reset_internal(self):
        """
        シミュレーション内部状態をリセット.
        """
        # ManipulationEnvの_reset_internalを呼ぶ（PickPlaceのは呼ばない）
        # PickPlaceの_reset_internalは不要なオブジェクトを処理するため
        from robosuite.environments.manipulation.manipulation_env import ManipulationEnv
        ManipulationEnv._reset_internal(self)

        # オブジェクト配置のサンプリング
        if not self.deterministic_reset:
            object_placements = self.placement_initializer.sample()

            for obj_pos, obj_quat, obj in object_placements.values():
                # ジョイント位置を設定
                self.sim.data.set_joint_qpos(
                    obj.joints[0],
                    np.concatenate([np.array(obj_pos), np.array(obj_quat)])
                )

        # ビン位置を設定
        self.sim.model.body_pos[self.sim.model.body_name2id("bin1")] = self.bin1_pos
        self.sim.model.body_pos[self.sim.model.body_name2id("bin2")] = self.bin2_pos

    def _check_success(self):
        """
        どちらかのCanがbin2に入っているかチェック.

        Returns:
            bool: いずれかのCanがbin2内にあればTrue
        """
        for i, obj in enumerate(self.objects):
            obj_pos = self.sim.data.body_xpos[self.obj_body_id[obj.name]]
            # bin2内にあるかチェック
            if not self.not_in_bin(obj_pos, i % 4):  # bin_idは0-3の範囲
                self.objects_in_bins[i] = 1
            else:
                self.objects_in_bins[i] = 0

        return np.sum(self.objects_in_bins) > 0

    @property
    def _get_can_positions(self):
        """
        2つのCanの現在位置を取得.

        Returns:
            dict: Can名と位置の辞書
        """
        positions = {}
        for obj in self.objects:
            positions[obj.name] = self.sim.data.body_xpos[self.obj_body_id[obj.name]].copy()
        return positions
