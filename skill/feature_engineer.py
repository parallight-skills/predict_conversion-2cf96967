"""SKILL #1 —— 特征工程(「如何处理数据」)。
把原始 6 个特征变换成「更可学」的特征。

⚠️ 现在是身份变换(原样返回、啥也没做)——这就是为什么 raw 流水线只有约 0.55(≈瞎猜):
这道题的信号几乎全藏在**特征的交互**里(x_i·x_j)和**非线性**里(x_i²),纯线性模型抓不到。

指挥你的 agent 把它改成真特征工程:加上两两交互项 x_i*x_j、平方项 x_i**2,
让藏起来的非线性信号变得「线性可分」。这是本题**价值最高的一件 skill**。
约束:只看特征本身做变换,绝不读 ml/_truth/。"""

def engineer(X):
    out = []
    for row in X:
        # 1. 原始特征 (6 个)
        feats = list(row)
        # 2. 平方项 (6 个): x_i² —— 捕捉单变量非线性(如倒 U 型)
        feats += [x * x for x in row]
        # 3. 两两交互项 (C(6,2)=15 个): x_i * x_j —— 捕捉两变量的联合效应
        n = len(row)
        for i in range(n):
            for j in range(i + 1, n):
                feats.append(row[i] * row[j])
        out.append(feats)
    return out
