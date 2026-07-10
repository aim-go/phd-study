基于MCP（Model Context Protocol）协议系统的运行流程：

- 一、在 VSCode 等 IDE 上使用的 AI 插件属于 **MCP Client**。用户输入 Prompt 后，MCP Client 将 Prompt（以及可用工具列表）组装成某种格式的 **request** 发送给 AI 模型，类似如下格式：
	``` json
	{	
		"model": "gpt-5.5",  
		"messages": [  
			{  
				"role": "user",  
				"content": "帮我看看 main.cpp 有没有内存泄漏。"  
			}  
		],  
		"tools":[{可用工具1},{可用工具2},{可用工具3},{可用工具4}]
	```
- 二、大模型分析 MCP client 的 request，返回一个结构化的 **Tool Call（工具调用请求）** ，例如：
	``` json
		{
	  "name": "read_file",
	  "input": {
	    "path": "main.cpp"
	}
	```

-  三、MCP Client 解析这个Tool Call请求，通过 MCP 协议调用对应的 MCP Server；
-  四、MCP Server 执行具体操作（例如读文件、执行 Git、访问数据库等），把执行结果返回给 MCP Client；
-  五、MCP Client 再将结果发送给 AI 模型，模型最终生成回复。

``` txt

┌────────────┐
│   用户      │
└─────┬──────┘
      │ Prompt
      ▼
┌────────────┐
│ MCP Client │   （VSCode插件、Claude Desktop、Cursor等）
└─────┬──────┘
      │
      ▼
┌────────────┐
│  AI Model  │
└─────┬──────┘
      │
      │ 返回：
      │ "我需要调用 read_file 工具"
      ▼
┌────────────┐
│ MCP Client │   ← 解析AI返回的Tool Call
└─────┬──────┘
      │
      │ MCP协议
      ▼
┌────────────┐
│ MCP Server │
└─────┬──────┘
      │
      │ 真正执行
      ▼
 文件 / Git / 数据库 / 浏览器 / Docker ...
      │
      ▼
┌────────────┐
│ MCP Client │
└─────┬──────┘
      │ 工具执行结果
      ▼
┌────────────┐
│  AI Model  │
└─────┬──────┘
      │ 最终回答
      ▼
     用户  
```

---

