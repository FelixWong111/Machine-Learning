import pandas as pd

# 读取数据（指定列名，对应iris.names里的特征）
column_names = ['花萼长度', '花萼宽度', '花瓣长度', '花瓣宽度', '类别']
iris_df = pd.read_csv('dataset/iris.data', names=column_names)

# 查看前5行数据
print(iris_df.head())

# 把类别（字符串）转成数字（0/1/2）
iris_df['类别'] = iris_df['类别'].map({
    'Iris-setosa': 0,
    'Iris-versicolor': 1,
    'Iris-virginica': 2
})

#训练/测试集划分工具
from sklearn.model_selection import train_test_split
#逻辑回归算法
from sklearn.linear_model import LogisticRegression
#准确性评估工具
from sklearn.metrics import accuracy_score

# 分离特征和标签
#按列删除'类别'这一列
X = iris_df.drop('类别', axis=1)
#只保留'类别'这一列
y = iris_df['类别']

# 划分训练集（80%）和测试集（20%）
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 训练模型（逻辑回归）
#提出一个全新model
model = LogisticRegression()
#用训练集训练此逻辑回归model
model.fit(X_train, y_train)

# 测试模型
#用训练好的模型预测X测试集对应的标签，储存在y_pred中
y_pred = model.predict(X_test)
print(f"模型准确率：{accuracy_score(y_test, y_pred):.2f}")  # 鸢尾花数据集准确率基本能到95%+