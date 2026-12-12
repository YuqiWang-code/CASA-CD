# La_LGR 部署等价与李代数验收（LA-LGR, RepH v3）

`la_verify.py` 记录 LA1–LA4 验收数字（与 `models_RepH/Code/tests/test_la_lgr.py` 同一套检查）：
expm 一致性、流形误差、boost/rotation 半径、六臂折叠（fp64/fp32）、梯度、批量与网格独立性。
MATLAB 侧入口 `la_verify.m`（由 `Simulation/run_all.m` 调用）。

`results/p1_results.csv` 为服务器 P1 消融（LEVIR/SYSU，8 臂，8K 步，seed 2333，val-only）的 val probe 读数。

复现：
```
cd models_RepH/Simulation/LA_LGR && python la_verify.py
```
结论见 `docs/temporary/RepH/RepH_v3_LA-LGR_结论.md`。
