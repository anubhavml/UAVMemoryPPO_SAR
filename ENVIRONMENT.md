# Software environment

Versions used for every training run and test of the paper.

| Item | Version |
|---|---|
| Isaac Lab base commit | `3d493f8a40c2e029d629b56fd1d45852563c34c9` (isaac-sim/IsaacLab) |
| isaaclab extension | 0.47.7 |
| Isaac Sim | 5.1.0 (pip) |
| Python | 3.11.14 |
| PyTorch / CUDA | 2.7.0+cu128 / 12.8 |
| rsl-rl-lib | 3.0.1 |
| tensordict | 0.12.4 |
| gymnasium | 1.2.1 |
| GPU | 2 x NVIDIA RTX 4000 SFF Ada Generation, driver 580.178.04 |

## Change to rsl-rl-lib

rsl-rl-lib is installed from PyPI and needs one change to work with tensordict 0.12. In `rsl_rl/utils/utils.py`
(line 242), replace `if "policy" in obs:` with `if "policy" in obs.keys():`. SHA-256 of the installed files after
this change:

```
87e7b0ca48b9d6718aa7acd2082470a26eb8b58e29393a321a4515988917e6b5  ./algorithms/distillation.py
82800dabead2a8e8fbc22162d34358cbafefefa81e620bbe1fbfea4b034e1205  ./algorithms/__init__.py
deafc8c947eba4df3e91b393869426cdab8d7b71e05974c3734125d2331d7d1c  ./algorithms/ppo.py
8b187dca6d7ca5f9f4ab6a8c30218ca7bd6d3f952706526cad4ae156d1541870  ./env/__init__.py
3259f10efcdfa853499bf9ecc669ce25d4763450adcc272182bdb5326523b14d  ./env/vec_env.py
eca880a726873a075dc37aba1c4da3bfa8f7a19df45ed963964e864b48c6bfcc  ./__init__.py
20c6396d32802112dc217ba51add5fe7f7953518a0c7cdb4b7da51f77dc30b6e  ./modules/actor_critic.py
7d4e68eea36fca034c35efe8957306f207fa9ad6a5baa7bc21152a2528e36a7d  ./modules/actor_critic_recurrent.py
0704f816198f1fb6dafcc4b549ac60f2f8f9cf728b826a8fee0ce318c3043a11  ./modules/__init__.py
7e3ada5b21abc9f8585b41a337fc0b5f34e9ed1cbb99cb8d350d2e31a9469ba8  ./modules/rnd.py
3f4d9f3abdba95b4bf0b2f0cf462831d7643430d8a7c779f85204d16f5e3610d  ./modules/student_teacher.py
6aefa2592997e208c7df5d8bc19d3d6fad9269d5b0c72659399ef62ef618391f  ./modules/student_teacher_recurrent.py
e22576c75b1f778f07cd88e117cc3d9bfd6697b7aa6d331310139c9c6e1a09f6  ./modules/symmetry.py
6d2f9568e5ad146ae1b40e992d72ef5d799f6b2b2942c429a282ee63063f1745  ./networks/__init__.py
3650766f1262ae939c04726fc1f19b5a397beefb099b0a6d63a6314298233bc9  ./networks/memory.py
ea52cb5b27e6d986731ac657bcc37f8b74a1e5630e8a8fb323986ed2b6c01b23  ./networks/mlp.py
7db82f8021d62a660b4229782b52ac47e32d781206dba709d6bc436bf13f6672  ./networks/normalization.py
ccf772244c6da84c26b81038d3a60a906ce69bf4140c1e67690b8158833bc482  ./runners/distillation_runner.py
ca4c3e548c0f2679314efb8f4ceba568e36ca8ac5009cc0c352788888ecc4846  ./runners/__init__.py
e51e4dd49664ccc8743a16b71d2971d392f40a6988136f10fe8c5f03ab6a83b5  ./runners/on_policy_runner.py
599a712105321c64423e65777d709ace050ef46d5f98b8791d697b9c4e55106e  ./storage/__init__.py
10510c1c0e7b250a343ba923a4747a5c337b78c286c1dd5d684128305ee0afa1  ./storage/rollout_storage.py
e762d7c1f6967c29c25c380371364dd39b2eed958a3d76272be0f1e67e5af086  ./utils/__init__.py
1a30b7fe45ce1ba9be52c07d050678a23fe57e61ae25465af4159c93af195d40  ./utils/neptune_utils.py
24a7ee8baa9873dc7f47e59f71f809fae0c8e08b3e1a977e1bf2d86a56edaef2  ./utils/utils.py
875443f672af864930aee511c4dfd8b362b0b066c9cd54bd57b0513dd10336b2  ./utils/wandb_utils.py
```

## Launching

Isaac Sim needs a libstdc++ that provides GLIBCXX_3.4.31. If the system library is older, preload the one of the
Python environment, for example `export LD_PRELOAD="$CONDA_PREFIX/lib/libstdc++.so.6"`.
