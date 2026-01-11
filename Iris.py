import pandas as pd

# 读取数据（指定列名，对应iris.names里的特征）
column_names = ['花萼长度', '花萼宽度', '花瓣长度', '花瓣宽度', '类别']
iris_df = pd.read_csv('iris.data', names=column_names)

# 查看前5行数据
print(iris_df.head())

# 把类别（字符串）转成数字（0/1/2）
iris_df['类别'] = iris_df['类别'].map({
    'Iris-setosa': 0,
    'Iris-versicolor': 1,
    'Iris-virginica': 2
})

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# 分离特征和标签
X = iris_df.drop('类别', axis=1)
y = iris_df['类别']

# 划分训练集（80%）和测试集（20%）
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 训练模型（逻辑回归）
model = LogisticRegression()
model.fit(X_train, y_train)

# 测试模型
y_pred = model.predict(X_test)
print(f"模型准确率：{accuracy_score(y_test, y_pred):.2f}")  # 鸢尾花数据集准确率基本能到95%+