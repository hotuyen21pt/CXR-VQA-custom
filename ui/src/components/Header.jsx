// Title, model status, and -- behind the gear -- the backend address.
//
// The committee needs to see one thing up here: whether the model is ready.
// Which adapter, which base weights and where the server lives are for the
// person running the demo, so they sit in the settings drawer.

import { useState } from 'react'

export default function Header({ backend, onBackend, health, error, onRetry }) {
  const [open, setOpen] = useState(false)
  const state = health?.state
  const tone =
    error ? 'bad' : state === 'ready' || state === 'cold' ? 'good'
      : state === 'mock' ? 'warn' : state === 'error' ? 'bad' : 'warn'

  const label =
    error ? 'Không kết nối được máy chủ'
      : state === 'mock' ? 'Chế độ thử (không có model)'
        : state === 'ready' ? 'Model sẵn sàng'
          : state === 'loading' ? 'Đang nạp model…'
            : state === 'error' ? 'Model lỗi'
              : state === 'cold' ? 'Sẵn sàng (nạp model ở câu đầu tiên)'
                : 'Đang kiểm tra…'

  return (
    <header className="header">
      <div className="brand">
        <div className="logo">CXR</div>
        <div>
          <strong>Hỏi đáp ảnh X-quang ngực</strong>
          <div className="sub">
            MedGemma-4B {health?.adapter ? 'fine-tune trên VinDr-CXR-VQA' : 'gốc (chưa fine-tune)'}
          </div>
        </div>
      </div>

      <div className="header-right">
        <div className={`badge ${tone}`} title={error || health?.error || ''}>
          <span className="dot" />
          {label}
        </div>
        <button
          className={`icon ${open ? 'on' : ''}`}
          onClick={() => setOpen((v) => !v)}
          title="Cài đặt"
          aria-label="Cài đặt"
        >
          ⚙
        </button>
      </div>

      {open && (
        <div className="settings">
          <label className="backend">
            <span className="muted">Máy chủ</span>
            <input
              value={backend}
              onChange={(e) => onBackend(e.target.value)}
              spellCheck={false}
              placeholder="http://127.0.0.1:8000"
            />
          </label>
          <button className="ghost" onClick={onRetry}>Kiểm tra lại</button>
          {health && !error && (
            <div className="health muted">
              <span>{health.mode}</span>
              <span>·</span>
              <span title={health.model}>{health.model.split('/').pop()}</span>
              {health.adapter && (
                <>
                  <span>·</span>
                  <span className="mono" title={health.adapter}>
                    {health.adapter.split(/[\\/]/).pop()}
                  </span>
                </>
              )}
              <span>·</span>
              <span>{health.images_indexed.toLocaleString()} ảnh</span>
              {!health.dataset_dir_exists && (
                <span className="warn-text" title={health.dataset_dir}>
                  · thiếu thư mục ảnh
                </span>
              )}
            </div>
          )}
        </div>
      )}
    </header>
  )
}
