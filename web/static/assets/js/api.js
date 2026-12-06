/* TomatoGuard API 封装：全站唯一的接口地址与请求入口。
 *
 * 约定（与 A/B/D 冻结）：
 *   - 接口基址来自 <meta name="api-base" content="/api">，页面不得自行拼接路径
 *   - 错误体统一 {detail: "..."}；4xx/5xx 一律抛 ApiError，UI 只展示 detail
 *   - 所有写操作走 credentials: same-origin，登录态由 Cookie 维护
 *
 * 公共契约（已冻结）：
 *   POST   /images                         上传图片（multipart: file/source/collected_at/note）
 *   GET    /annotations/next               取下一张盲标图片（响应隐藏原标签）
 *   POST   /annotations                    提交标注 {image_id,label,note}
 *   GET    /annotations/conflicts          冲突列表
 *   POST   /annotations/{id}/review        复审 {decision:"a"|"b"|"invalid"}
 *   GET    /annotations/stats              标注统计
 *   GET    /datasets/{id}/export           导出数据集（文件流）
 *   GET    /history                        识别历史列表
 *   DELETE /history                        清空识别历史
 *   GET    /models                         模型版本列表
 *   POST   /models/{id}/activate           启用模型（管理员）
 *
 * 页面还需要、待 B 补齐的读接口（本文件集中声明，页面不散落）：
 *   GET    /images                         图片列表 ?q=&source=&page=&page_size=
 *   GET    /images/{id}/versions           图片版本历史
 *   GET    /datasets                       数据集列表（导出下拉）
 *   GET    /history/{id}                   单条预测详情（含图片）
 *   DELETE /history/{id}                   删除单条预测
 */

(function () {
  "use strict";

  const TG = (window.TG = window.TG || {});

  const meta = document.querySelector('meta[name="api-base"]');
  const BASE = (TG.API_BASE || (meta && meta.getAttribute("content")) || "/api").replace(/\/+$/, "");

  class ApiError extends Error {
    constructor(message, status, data) {
      super(message);
      this.name = "ApiError";
      this.status = status;
      this.data = data || null;
    }
    get notReady() {
      return this.status === 404 || this.status === 405 || this.status === 501;
    }
    get unauthorized() {
      return this.status === 401;
    }
  }

  function url(path, query) {
    let full = BASE + (path.startsWith("/") ? path : "/" + path);
    if (query) {
      const qs = new URLSearchParams();
      Object.keys(query).forEach((key) => {
        const value = query[key];
        if (value === undefined || value === null || value === "") return;
        qs.append(key, value);
      });
      const text = qs.toString();
      if (text) full += "?" + text;
    }
    return full;
  }

  async function request(path, options) {
    const opts = options || {};
    const init = {
      method: opts.method || "GET",
      credentials: "same-origin",
      cache: "no-store",
      headers: Object.assign({ Accept: "application/json" }, opts.headers || {}),
      signal: opts.signal,
    };
    if (opts.body !== undefined) {
      if (opts.body instanceof FormData) {
        init.body = opts.body; /* 交给浏览器自己带 boundary */
      } else if (typeof opts.body === "string") {
        init.body = opts.body;
      } else {
        init.headers["Content-Type"] = "application/json";
        init.body = JSON.stringify(opts.body);
      }
    }

    let response;
    try {
      response = await fetch(url(path, opts.query), init);
    } catch (error) {
      if (error && error.name === "AbortError") throw error;
      throw new ApiError("无法连接服务，请确认后端已启动", 0, null);
    }

    if (opts.raw) {
      if (!response.ok) throw new ApiError(await readDetail(response), response.status);
      return response;
    }

    if (response.status === 204) return null;
    const type = response.headers.get("content-type") || "";
    const data = type.includes("application/json") ? await response.json().catch(() => null) : null;
    if (!response.ok) {
      const detail = (data && (data.detail || data.message)) || defaultMessage(response.status);
      throw new ApiError(typeof detail === "string" ? detail : JSON.stringify(detail), response.status, data);
    }
    return data;
  }

  async function readDetail(response) {
    try {
      const data = await response.json();
      return (data && data.detail) || defaultMessage(response.status);
    } catch (_) {
      return defaultMessage(response.status);
    }
  }

  function defaultMessage(status) {
    if (status === 401) return "登录状态已失效，请重新登录";
    if (status === 403) return "没有权限执行该操作";
    if (status === 404) return "接口尚未就绪（404），等待后端提供";
    if (status === 413) return "文件过大，请压缩后重试";
    if (status === 422) return "提交的数据格式不正确";
    if (status >= 500) return "服务端异常（" + status + "），请稍后重试";
    return "请求失败（" + status + "）";
  }

  /* 带上传进度的 multipart 请求（fetch 拿不到进度） */
  function upload(path, formData, onProgress) {
    return new Promise((resolve, reject) => {
      const xhr = new XMLHttpRequest();
      xhr.open("POST", url(path));
      xhr.withCredentials = true;
      xhr.responseType = "json";
      if (onProgress && xhr.upload) {
        xhr.upload.addEventListener("progress", (event) => {
          if (event.lengthComputable) onProgress(event.loaded / event.total);
        });
      }
      xhr.addEventListener("load", () => {
        const data = xhr.response;
        if (xhr.status >= 200 && xhr.status < 300) {
          resolve(data);
          return;
        }
        const detail = (data && (data.detail || data.message)) || defaultMessage(xhr.status);
        reject(new ApiError(typeof detail === "string" ? detail : JSON.stringify(detail), xhr.status, data));
      });
      xhr.addEventListener("error", () => reject(new ApiError("上传失败，网络不可用", 0)));
      xhr.addEventListener("abort", () => reject(new ApiError("已取消上传", 0)));
      xhr.send(formData);
    });
  }

  /* 下载文件流（导出）：解析 Content-Disposition 里的文件名 */
  async function download(path, query, fallbackName) {
    const response = await request(path, { raw: true, query: query });
    const disposition = response.headers.get("content-disposition") || "";
    const match = /filename\*?=(?:UTF-8'')?"?([^";]+)"?/i.exec(disposition);
    let filename = fallbackName || "export";
    if (match && match[1]) {
      try {
        filename = decodeURIComponent(match[1]);
      } catch (_) {
        filename = match[1];
      }
    }
    const blob = await response.blob();
    const objectUrl = URL.createObjectURL(blob);
    TG.download(objectUrl, filename);
    setTimeout(() => URL.revokeObjectURL(objectUrl), 4000);
    return filename;
  }

  TG.ApiError = ApiError;
  TG.api = {
    base: BASE,
    url: url,
    request: request,
    upload: upload,
    download: download,
    get: (path, query, options) => request(path, Object.assign({ query }, options)),
    post: (path, body, options) => request(path, Object.assign({ method: "POST", body }, options)),
    put: (path, body, options) => request(path, Object.assign({ method: "PUT", body }, options)),
    del: (path, options) => request(path, Object.assign({ method: "DELETE" }, options)),
  };

  /* ------------------------------------------------------------ 状态渲染 */

  const UI = (TG.ui = {});

  function mount(target) {
    if (typeof target === "string") return document.querySelector(target);
    return target;
  }

  UI.loading = function (target, text) {
    const el = mount(target);
    if (!el) return;
    el.hidden = false;
    el.innerHTML =
      '<div class="state-block is-loading"><span class="state-spinner" aria-hidden="true"></span>' +
      "<p>" + TG.escape(text || "加载中…") + "</p></div>";
  };

  UI.empty = function (target, text, actionHtml) {
    const el = mount(target);
    if (!el) return;
    el.hidden = false;
    el.innerHTML =
      '<div class="state-block"><p>' + TG.escape(text || "暂无数据") + "</p>" +
      (actionHtml || "") + "</div>";
  };

  UI.error = function (target, message, retry) {
    const el = mount(target);
    if (!el) return;
    el.hidden = false;
    el.innerHTML =
      '<div class="state-block is-error"><p>' + TG.escape(message || "加载失败") + "</p>" +
      (retry ? '<button class="btn btn-ghost btn-sm" data-retry>重试</button>' : "") +
      "</div>";
    if (retry) {
      el.querySelector("[data-retry]").addEventListener("click", retry);
    }
  };

  UI.hide = function (target) {
    const el = mount(target);
    if (el) {
      el.hidden = true;
      el.innerHTML = "";
    }
  };
})();
