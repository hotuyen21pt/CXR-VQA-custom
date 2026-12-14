// Vietnamese names for what the committee reads on screen. The English name
// stays beside it: it is what the model writes and what the paper uses.

export const FINDING_VI = {
  'Aortic enlargement': 'Phình động mạch chủ',
  Atelectasis: 'Xẹp phổi',
  Calcification: 'Vôi hoá',
  Cardiomegaly: 'Tim to',
  Consolidation: 'Đông đặc phổi',
  ILD: 'Bệnh phổi kẽ',
  Infiltration: 'Thâm nhiễm',
  'Lung Opacity': 'Mờ phổi',
  'Nodule/Mass': 'Nốt / khối',
  'Other lesion': 'Tổn thương khác',
  'Pleural effusion': 'Tràn dịch màng phổi',
  'Pleural thickening': 'Dày màng phổi',
  Pneumothorax: 'Tràn khí màng phổi',
  'Pulmonary fibrosis': 'Xơ phổi',
}

export const TYPE_VI = {
  Where: 'Hỏi vị trí',
  What: 'Hỏi là bệnh gì',
  Is_there: 'Hỏi có / không',
  Yes_No: 'Hỏi có / không',
  How_many: 'Hỏi số lượng',
  Which: 'Hỏi vùng nào',
}

export const findingVi = (name) => FINDING_VI[name] || name
export const typeVi = (t) => TYPE_VI[t] || t
