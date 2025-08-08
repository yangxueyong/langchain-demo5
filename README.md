
### 轻量级智能问答小助手，如果询问的是订单状态相关问题时，则执行本地方法，其他问题则根据资料库回答

### 环境：
mac m1, python3.10


- 1，首先安装chroma
docker pull chromadb/chroma:1.0.16.dev64

```
docker run -d -p 8000:8000 \
  --name chroma-1.0.16.dev64 \
  -v /Users/yxy/work/docker/data/chroma/chroma_data.1.0.16.dev64:/chroma/chroma \
  chromadb/chroma:1.0.16.dev64
```


- 2，使用中文停用词：
> https://github.com/goto456/stopwords
>> cn_stopwords.txt


- 3，bge-small-zh-v1.5下载地址，要下载所有内容
> 下载地址 https://huggingface.co/BAAI/bge-small-zh-v1.5/tree/main
> 
> 存放本地 /Users/yxy/work/ai/model-new/bge-small-zh-v1.5
> 


- 4，安装插件
```
pip install numpy==1.26.4
pip install -r requirements.txt --ignore-installed
```

- 5，首先执行数据向量化 
```
general-rag-save.py
注意修改脚本中各个组件的路径
```
![图片描述](img/load-data.png)


- 6，使用
```
在使用之前需要去deepseek申请api_key
并在环境变量中设置DEEPSEEK_API_KEY=你的api_key
然后执行
order_agent-llm5.py
注意修改脚本中各个组件的路径
```
![图片描述](img/use1.png)
![图片描述](img/use2.png)
