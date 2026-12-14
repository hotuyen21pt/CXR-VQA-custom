// The X-ray, with the asked lesion's box and the model's boxes drawn on it.
//
// Only one ground-truth box is drawn: the one the dataset ties to this
// question (`target_box`). An image carries every radiologist's box for every
// finding, often three near-copies of one lesion; drawing them all buries the
// one the question is about.
//
// Boxes arrive as `rel`, 0-1 of the image's own extent, and are laid out as
// percentages, so the overlay is right at any rendered size.

import { findingVi } from '../labels.js'

function Box({ rel, kind, label }) {
  const [x1, y1, x2, y2] = rel
  const style = {
    left: `${x1 * 100}%`,
    top: `${y1 * 100}%`,
    width: `${(x2 - x1) * 100}%`,
    height: `${(y2 - y1) * 100}%`,
  }
  return (
    <div className={`box ${kind}`} style={style}>
      {label && <span className="tag">{label}</span>}
    </div>
  )
}

function Waiting({ elapsed, expected }) {
  const pct = Math.min(95, (elapsed / Math.max(expected, 1)) * 100)
  return (
    <div className="scrim">
      <div className="wait">
        <div className="spinner" />
        <div>Model đang đọc ảnh và trả lời…</div>
        <div className="bar"><span style={{ width: `${pct}%` }} /></div>
        <div className="muted small">
          {Math.round(elapsed)} giây / khoảng {Math.round(expected)} giây
        </div>
      </div>
    </div>
  )
}

export default function Viewer({
  src, result, showGt, showPred, onToggleGt, onTogglePred,
  busy, elapsed, expected, empty,
}) {
  const target = result?.target_box
  const predBoxes = result?.pred_boxes || []

  return (
    <div className="viewer">
      <div className="stage">
        {empty && (
          <div className="placeholder muted">
            <div className="big">🩻</div>
            Chọn một câu hỏi ở cột bên trái
          </div>
        )}
        {src && (
          <div className="frame">
            <img src={src} alt="Ảnh X-quang ngực" />
            {showGt && target && (
              <Box rel={target.rel} kind="gt" label={`Bác sĩ: ${findingVi(target.class_name)}`} />
            )}
            {showPred && predBoxes.map((b, i) => (
              <Box key={i} rel={b.rel} kind="pred" label="Model" />
            ))}
            {result?.mock && <span className="chip warn mock">CHẾ ĐỘ THỬ</span>}
            {busy && <Waiting elapsed={elapsed} expected={expected} />}
          </div>
        )}
      </div>

      {src && (
        <div className="legend">
          <label className={showGt ? '' : 'off'}>
            <input type="checkbox" checked={showGt} onChange={onToggleGt} />
            <span className="swatch gt" /> Vùng bác sĩ khoanh
          </label>
          <label className={showPred ? '' : 'off'}>
            <input type="checkbox" checked={showPred} onChange={onTogglePred} />
            <span className="swatch pred" /> Vùng model khoanh
          </label>
        </div>
      )}
    </div>
  )
}
