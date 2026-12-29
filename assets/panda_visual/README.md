# Franka Emika Panda render meshes

The 55 OBJ files come from [MuJoCo Menagerie, Franka Emika Panda](https://github.com/google-deepmind/mujoco_menagerie/tree/main/franka_emika_panda/assets). [sources.json](sources.json) records the upstream Git blob IDs. Their contents were checked against those IDs. The remaining finger mesh doubles as a collision mesh and lives with [the original model and its collision assets](../../pilot/third_party/panda). The XML used for both groups has Git blob ID `9592be16b71b25b3591d4dc8aadc6343ede3b38b`. See [LICENSE](LICENSE).

The two-arm scene in [rig.py](../../lab/dual/rig.py) derives the second arm from that XML in memory. It changes the gripper servo and contact parameters, replaces one hand's fingers with a spring pen and adds a free rigid body, illumination, cameras and a support. The replay renderer tints support-arm surfaces. The underlying OBJ files are unchanged.
