# RAG 数据处理服务 (Python 3.10 + Chroma)

这是一个可运行的 RAG 数据处理服务，支持上传 `txt` / `pdf` / `md` 文档，将文本切分后向量化并存储到 Chroma。

## 功能

- 上传文档并入库：`POST /ingest`
- 向量检索：`POST /search`
- 健康检查：`GET /health`
- 网页上传入口：`GET /`
- 网页查询入口：`GET /search-page`
- 向量持久化目录：`./chroma_db`
- 上传和查询都优先使用本地模型（本地不可用时再尝试在线，最后哈希兜底）

## 环境要求

- Windows / Linux / macOS
- Python 3.10

## 快速启动

1. 创建并激活虚拟环境

```bash
python -m venv .venv
.venv\Scripts\activate
```

2. 安装依赖

```bash
pip install -r requirements.txt
```

3. 配置环境变量

```bash
copy .env .env
```

4. 启动服务

```bash
python run.py
```

启动后访问：

- 上传页面：`http://127.0.0.1:8000/`
- 查询页面：`http://127.0.0.1:8000/search-page`
- API 文档：`http://127.0.0.1:8000/docs`

## API 示例

### 1) 上传文档

```bash
curl -X POST "http://127.0.0.1:8000/ingest" ^
  -H "accept: application/json" ^
  -H "Content-Type: multipart/form-data" ^
  -F "file=@example.md"
```

### 2) 检索

```bash
curl -X POST "http://127.0.0.1:8000/search" ^
  -H "Content-Type: application/json" ^
  -d "{\"query\":\"RAG是什么？\",\"top_k\":5}"
```

## 项目结构

```text
zdh_rag/
  app/
    services/
      chroma_store.py
      document_loader.py
      embedding_service.py
      ingest_service.py
      text_splitter.py
    utils/
      file_utils.py
    config.py
    main.py
    schemas.py
  .env.example
  requirements.txt
  run.py
```

## 可调参数

在 `.env` 中可调整：

- `EMBEDDING_MODEL_NAME`：向量模型（默认多语言模型）
- `LOCAL_EMBEDDING_MODEL_PATH`：本地模型目录（默认 `./models/embedding`）
- `PREFER_LOCAL_MODEL`：是否优先本地模型（默认 `true`）
- `CHUNK_SIZE` / `CHUNK_OVERLAP`：切片大小与重叠
- `CHROMA_PERSIST_DIR`：向量库存储路径
