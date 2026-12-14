// Left column: pick a question from the dataset, or drop in your own X-ray.
//
// A dataset question brings the radiologist's box for the lesion it asks
// about, so the answer can be checked on the spot. An uploaded image has no
// such box, which the result panel says rather than showing an empty score.

import { useRef } from 'react'
import { findingVi, typeVi } from '../labels.js'

// The difference that matters to a viewer is whether the model saw the image
// while training: a right answer on `train` proves nothing.
const SPLITS = [
  ['val', 'Kiểm định', 'Ảnh model chưa từng thấy. Bảng 4–6 của paper tính trên tập này.'],
  ['test', 'Kiểm tra', '300 ảnh, là tập con của tập kiểm định.'],
  ['train', 'Huấn luyện', 'Model đã thấy những ảnh này lúc train.'],
]

export default function SamplePicker({
  split, onSplit, counts,
  query, onQuery,
  type, onType, questionTypes,
  samples, total, loading,
  selectedId, onSelect,
  upload, onUpload, onClearUpload,
}) {
  const fileRef = useRef(null)

  function readFile(file) {
    if (!file) return
    const reader = new FileReader()
    reader.onload = () => onUpload({ name: file.name, dataUrl: reader.result })
    reader.readAsDataURL(file)
  }

  return (
    <aside className="picker">
      <h2 className="col-title">1 · Chọn câu hỏi</h2>

      <div className="tabs">
        {SPLITS.map(([s, name, hint]) => (
          <button
            key={s}
            className={s === split ? 'tab on' : 'tab'}
            onClick={() => onSplit(s)}
            disabled={!counts?.[s]}
            title={hint}
          >
            {name}
            {counts?.[s] ? <em>{counts[s].toLocaleString()} câu</em> : null}
          </button>
        ))}
      </div>

      {split === 'train' && (
        <p className="notice">
          Model đã học trên những ảnh này, nên trả lời đúng ở đây không chứng
          minh gì. Hãy dùng tập <strong>Kiểm định</strong> để đánh giá.
        </p>
      )}

      <div className="filters">
        <input
          value={query}
          onChange={(e) => onQuery(e.target.value)}
          placeholder="🔍 Tìm theo câu hỏi hoặc tên bệnh…"
        />
        <select value={type} onChange={(e) => onType(e.target.value)}>
          <option value="">Mọi loại câu hỏi</option>
          {questionTypes.map((t) => (
            <option key={t} value={t}>{typeVi(t)}</option>
          ))}
        </select>
      </div>

      <div className="count muted">
        {loading ? 'Đang tải…' : `Hiện ${samples.length} / ${total.toLocaleString()} câu`}
      </div>

      <ul className="samples">
        {samples.map((s) => (
          <li
            key={s.sample_id}
            className={s.sample_id === selectedId && !upload ? 'on' : ''}
            onClick={() => onSelect(s)}
          >
            <div className="finding">
              {findingVi(s.gt_finding)}
              <span className="en"> · {s.gt_finding}</span>
            </div>
            <div className="q">{s.question}</div>
            <span className="chip">{typeVi(s.type)}</span>
          </li>
        ))}
      </ul>

      <div
        className={`drop ${upload ? 'on' : ''}`}
        onDragOver={(e) => e.preventDefault()}
        onDrop={(e) => {
          e.preventDefault()
          readFile(e.dataTransfer.files?.[0])
        }}
        onClick={() => fileRef.current?.click()}
      >
        <input
          ref={fileRef}
          type="file"
          accept="image/*"
          hidden
          onChange={(e) => readFile(e.target.files?.[0])}
        />
        {upload ? (
          <>
            <span className="mono ellip">{upload.name}</span>
            <button
              className="ghost tiny"
              onClick={(e) => { e.stopPropagation(); onClearUpload() }}
            >
              Bỏ ảnh
            </button>
          </>
        ) : (
          <span className="muted">⬆ Hoặc kéo-thả ảnh X-quang của bạn vào đây</span>
        )}
      </div>
    </aside>
  )
}
