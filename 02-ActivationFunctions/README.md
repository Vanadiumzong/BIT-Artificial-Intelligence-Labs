# 四种激活函数的函数值与梯度

手写 Sigmoid、Tanh、ReLU 和 LeakyReLU，使用自动求导检查 1001 个采样点。零点处 ReLU 的梯度约定为 0，LeakyReLU 为 0.01。

## 复现方法

本实现基于《人工智能基础》课程提供的代码框架。请使用对应题目的学生本地实验包，按照 requirements.txt 安装依赖。保留实验包中的 dataset.py 和配套数据，将本目录的 student.py 放入该实验包的副本，在同一目录执行 python student.py。

本目录仅包含实验实现和说明，未附课程数据、辅助模块及模型权重。
