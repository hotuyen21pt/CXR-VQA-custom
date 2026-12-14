// Right column: the verdict first, then what the model said, then -- folded
// away -- the numbers and raw text that produced the verdict.
//
// The verdict uses the asked lesion's own box (`target_box`), the same check
// as the grounding score in evaluate.py: a box that lands on a different
// lesion is a miss here, even though Table 5 would count it.

import { findingVi } from '../labels.js'

function Verdict({ ok, title, detail }) {
  const tone = ok == null ? 'none' : ok ? 'good' : 'bad'
  const mark = ok == null ? '–' : ok ? '✓' : '✗'
  return (
    <div className={`verdict ${tone}`}>
      <span className="mark">{mark}</span>
      <div>
        <div className="v-title">{title}</div>
        {detail && <div className="v-detail">{detail}</div>}
      </div>
    </div>
  )
}

function boxVerdict(result, thr, good) {
  if (!result.target_box) {
    return { ok: null, title: 'Không có vùng tham chiếu', detail: 'Câu hỏi tự nhập hoặc ảnh tải lên, nên không có box bác sĩ để so.' }
  }
  if (result.target_iou == null) {
    return { ok: false, title: 'Model không khoanh vùng nào', detail: null }
  }
  const v = result.target_iou
  const pct = `${Math.round(v * 100)}% trùng khớp (IoU ${v.toFixed(2)})`
  if (v >= good) return { ok: true, title: 'Khoanh vùng tốt', detail: pct }
  if (v >= thr) return { ok: true, title: 'Khoanh vùng chấp nhận được', detail: pct }
  return { ok: false, title: 'Khoanh vùng lệch', detail: `${pct}; cần ít nhất ${Math.round(thr * 100)}%` }
}

export default function ResultPanel({ result, meta, error, busy }) {
  if (error) {
    return (
      <section className="result">
        <h2 className="col-title">3 · Kết quả</h2>
        <div className="panel bad-panel">
          <h3>Có lỗi khi chạy model</h3>
          <pre className="raw">{error}</pre>
        </div>
      </section>
    )
  }
  if (!result) {
    return (
      <section className="result">
        <h2 className="col-title">3 · Kết quả</h2>
        <div className="panel muted empty-panel">
          {busy ? 'Đang chờ model trả lời…' : <>Bấm <strong>Hỏi model</strong> để xem câu trả lời.</>}
        </div>
      </section>
    )
  }

  const thr = meta?.iou_threshold ?? 0.3
  const good = meta?.good_iou ?? 0.5
  const asked = result.record?.gt_finding
  const bv = boxVerdict(result, thr, good)

  return (
    <section className="result">
      <h2 className="col-title">3 · Kết quả</h2>

      <div className="panel verdicts">
        {result.finding_named != null && (
          <Verdict
            ok={result.finding_named}
            title={result.finding_named ? 'Nhận ra đúng bệnh' : 'Không nhắc tới bệnh được hỏi'}
            detail={`${findingVi(asked)} (${asked})`}
          />
        )}
        <Verdict {...bv} />
      </div>

      <div className="panel">
        <h3>Model trả lời</h3>
        <p className="answer">{result.answer || <em className="muted">(trống)</em>}</p>
        {result.reason && (
          <>
            <h4>Giải thích của model</h4>
            <p className="reason">{result.reason}</p>
          </>
        )}
        {result.findings.length > 0 && (
          <>
            <h4>Bệnh được nhắc tới</h4>
            <div className="chips">
              {result.findings.map((f) => (
                <span key={f} className={`chip ${f === asked ? 'good' : ''}`} title={f}>
                  {findingVi(f)}
                </span>
              ))}
            </div>
          </>
        )}
        {typeof result.latency_s === 'number' && (
          <p className="muted small">Thời gian trả lời: {Math.round(result.latency_s)} giây</p>
        )}
      </div>

      <details className="panel">
        <summary>Chi tiết kỹ thuật</summary>
        {result.pred_boxes.length > 0 && (
          <table className="boxes">
            <thead>
              <tr><th>Model viết ra</th><th>Toạ độ pixel</th></tr>
            </thead>
            <tbody>
              {result.pred_boxes.map((b, i) => (
                <tr key={i}>
                  <td className="mono small">&lt;loc_{b.raw.join('_')}&gt;</td>
                  <td className="mono small">{b.pixel.map((v) => Math.round(v)).join(', ')}</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
        <p className="muted small">
          Ngưỡng của paper: khoanh trúng khi IoU ≥ {thr}, tốt khi IoU ≥ {good}.
          Hệ toạ độ model: {result.pred_space}.
        </p>
        {result.record?.gt_answer && (
          <>
            <h4>Đáp án mẫu trong dataset</h4>
            <pre className="raw">{result.record.gt_answer}</pre>
          </>
        )}
        <h4>Chuỗi model sinh ra</h4>
        <pre className="raw">{result.prediction}</pre>
      </details>
    </section>
  )
}
