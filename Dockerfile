# TomatoGuard Web 服务镜像（D 岗维护）
#
# 构建（在仓库根目录）：
#   docker build -t tomato-guard .
#
# 运行（权重不打进镜像，用挂载方式提供）：
#   docker run --rm -p 8000:8000 -v "${PWD}\runs:/app/runs:ro" tomato-guard
#   注意：PowerShell 用反引号续行，cmd 才用 ^，写成一行最省事
#
# 权重文件获取见 README 部署章节或 GitHub Release v1.0-e1b。
# 镜像内不包含任何 *.pth，缺少挂载时容器会直接报「找不到权重」。

FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    KMP_DUPLICATE_LIB_OK=TRUE \
    MPLBACKEND=Agg \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# 先装依赖，利用镜像层缓存
COPY requirements-web.txt ./
RUN pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements-web.txt

# 再拷代码
COPY . .

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=90s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=4).status==200 else 1)"

CMD ["python", "web/server.py", "--host", "0.0.0.0", "--port", "8000"]
