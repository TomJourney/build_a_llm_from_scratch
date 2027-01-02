import pandas as pd

# 创建平衡数据集
def create_balanced_dataset(df):
    # 统计垃圾消息spam的样本数量
    num_spam = df[df["Label"] == "spam"].shape[0] # 747

    # 随机采样非垃圾消息ham，使其数量与垃圾消息一致(从 4825 个非垃圾消息中采样 747个垃圾消息)
    ham_subset = df[df["Label"] == "ham"].sample(
        num_spam, random_state=123
    )

    # 将非垃圾消息(747个)与采样后的垃圾消息(747条)组合，构成平衡数据集
    balanced_df = pd.concat([
        ham_subset, df[df["Label"] == "spam"]
    ])
    return balanced_df
