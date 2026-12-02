import type {
  StationM7DualCi,
  StationM7EvaluationResponse,
  StationM7PerStationRow,
  StationM7VariableReport,
} from '@disaster-globe/shared';
import { escapeHtml } from '../globeConfig';
import { APP_I18N } from '../i18n';
import type { NearLocale } from '../near/i18n';

export interface M7StationViewState {
  variable: 't2m' | 'wind';
  domain: 'box' | 'vietnam';
}

export interface M7StationStrings {
  sectionTitle: string;
  sectionSubtitle: string;
  notAvailable: string;
  gateT2mPass: string;
  gateT2mFail: string;
  gateWindPass: string;
  gateWindFail: string;
  varTemp: string;
  varWind: string;
  domBox: string;
  domVietnam: string;
  colScenario: string;
  colModel: string;
  colRmse: string;
  colMae: string;
  colBias: string;
  colDualCi: string;
  s1Heading: string;
  s2Heading: string;
  scenarioS1Label: string;
  scenarioS2Label: string;
  modelRawGfs: string;
  modelV1: string;
  modelStationCal: string;
  modelIdw: string;
  modelM7: string;
  modelIfs00z: string;
  modelAifs00z: string;
  modelEra500z: string;
  dualCiFootnote: string;
  common00zHeading: string;
  common00zNote: string;
  lstChartTitle: (varLabel: string, domLabel: string) => string;
  lstChartCaption: string;
  distChartTitle: (varLabel: string) => string;
  distChartCaption: (innerKm: number, outerKm: number) => string;
  mapTitle: (varLabel: string, nStations: number) => string;
  mapLegendBetter: string;
  mapLegendWorse: string;
  op30dHeading: string;
  op30dDegradNone: string;
  unetHeading: string;
  unetNote: (vramMb: number) => string;
  vetoFailuresHeading: string;
  caveatsHeading: string;
  caveatLandLabel: string;
  caveatLandBody: string;
  caveatRepLabel: string;
  caveatRepBody: string;
  caveatWindLabel: string;
  caveatWindBody: string;
  caveatVnWindLabel: string;
  caveatVnWindBody: string;
  caveatGfsV16Label: string;
  caveatGfsV16Body: string;
  gfsMl2ModelTag: string;
  gfsMl2ScopeNote: string;
  gfsMl2StripNote: string;
  stratHeading: string;
  stratBadge: string;
  stratSummary: (
    domLabel: string,
    activeDelta: string,
    activeDayCi: string,
    offDelta: string,
  ) => string;
  stratV1StrongerNote: string;
  stratFutureHeading: string;
  stratFutureOptions: readonly string[];
  stratColSlice: string;
  stratRowV1Active: string;
  stratRowV1Off: string;
  stratRowCycle: (cyc: string) => string;
  stratRowValidHour: (vh: string) => string;
}

export const M7_I18N: Record<NearLocale, M7StationStrings> = {
  en: {
    sectionTitle: 'Milestone 7 — Station-Trained Multi-Cycle Check (GFS-ML v2)',
    sectionSubtitle:
      'LightGBM trained directly on 2022–2024 NOAA GHCNh stations across all 4 GFS cycles (00/06/12/18Z) + 3-hourly frames. Evaluated on 125 untouched test dates with 5-fold blocked spatial CV (100 km exclusion buffer) and dual day/spatial-block 95% CIs.',
    notAvailable: 'Milestone 7 station-trained evaluation report is not available yet.',
    gateT2mPass: '2m Temp → INTEGRATED (gfs_ml2, land only, 300–500 km)',
    gateT2mFail: '2m Temp → NOT INTEGRATED',
    gateWindPass: '10m Wind → INTEGRATED (sheltered wind only)',
    gateWindFail: '10m Wind → NOT INTEGRATED (veto: strongest 5% wind & VN afternoon)',
    varTemp: '2m Temperature (elev-adj, 6.5 K/km)',
    varWind: '10m Wind Speed',
    domBox: 'SE Asia Box (0–30°N, 90–130°E)',
    domVietnam: 'Vietnam Subset',
    colScenario: 'Scenario',
    colModel: 'Model',
    colRmse: 'RMSE',
    colMae: 'MAE',
    colBias: 'Bias',
    colDualCi: 'M7 − Baseline (Wider 95% CI)',
    s1Heading: 'S1 — Known Stations, Future Time (125 test dates, all 4 cycles)',
    s2Heading: 'S2 — Unseen Stations, Future Time (Primary Gate · 5-fold 100 km spatial CV)',
    scenarioS1Label: 'S1 (Known)',
    scenarioS2Label: 'S2 (Unseen)',
    modelRawGfs: 'Raw GFS',
    modelV1: 'GFS-ML v1 (ERA5 CNN)',
    modelStationCal: 'Station-Cal GFS (st×mo×hr)',
    modelIdw: 'IDW Spatial Transfer (5-NN)',
    modelM7: 'M7 LightGBM (Station-Trained)',
    modelIfs00z: 'ECMWF IFS (00Z common)',
    modelAifs00z: 'ECMWF AIFS (00Z common)',
    modelEra500z: 'ERA5 Reanalysis (00Z ref only)',
    dualCiFootnote:
      'Negative Δ = closer to station observations for M7. Decision gate uses the wider of 2,000-replicate day-level and 5-block spatial-block bootstrap 95% CIs.',
    common00zHeading: 'Common-Sample 00Z Reference (leads 12–120h where IFS/AIFS/ERA5 exist)',
    common00zNote:
      'Comparison on common 00Z samples only; this table reports station RMSE differences and does not rank GFS-ML v2 ahead of ECMWF IFS or AIFS. ERA5 is shown strictly as a reanalysis reference, not ground truth.',
    lstChartTitle: (v, d) => `RMSE vs Local Solar Hour (S2 Unseen · ${v} · ${d})`,
    lstChartCaption:
      'GFS-ML v1 is switched off at 06Z/18Z (13:00/01:00 ICT) by design; M7 corrects across the full diurnal cycle including afternoon heat (12–16 LST).',
    distChartTitle: (v) => `S2 Error vs Distance to Nearest Training Station (${v})`,
    distChartCaption: (innerKm, outerKm) =>
      `All S2 holdout stations lie ≥100 km outside training stations. Smooth support-radius taper set to ${innerKm}–${outerKm} km for map inference.`,
    mapTitle: (v, n) => `S2 Per-Station Improvement Map (${v} · ${n} stations)`,
    mapLegendBetter: 'Closer to obs (M7 < Raw GFS)',
    mapLegendWorse: 'Worse than Raw GFS',
    op30dHeading: 'Recent ~30-Day Operational-Like Check (all 4 cycles + 3-hourly frames)',
    op30dDegradNone: 'Zero statistically significant degradations across all 8 valid hours (00Z..21Z).',
    unetHeading: 'Optional GPU Comparison — Sparse-Supervision U-Net (AMP float16)',
    unetNote: (vram) =>
      `5-fold S2 spatial CV on 4 GB GPU (peak VRAM ${vram.toFixed(0)} MB): LightGBM outperformed the sparse-supervision U-Net on both Box and Vietnam unseen stations.`,
    vetoFailuresHeading: 'Triggered Veto Conditions (Why Wind Did Not Integrate)',
    caveatsHeading: 'Milestone 7 Scope & Caveats',
    caveatLandLabel: 'Land only & support radius:',
    caveatLandBody:
      'gfs_ml2 temperature corrections apply strictly on land cells (smooth land-fraction ramp 0.2→0.5) and fade smoothly to unmodified GFS beyond 300–500 km from training stations.',
    caveatRepLabel: 'Grid-cell vs point representativeness:',
    caveatRepBody:
      'Training targets subtract the 6.5 K/km hydrostatic elevation offset from GFS to each station so map inference adds the learned grid-cell correction to plain cell temperatures without elevation adjustment.',
    caveatWindLabel: 'Wind not integrated (station-like sheltered wind):',
    caveatWindBody:
      'Station-trained wind severely damped the strongest 5% of observed winds (+1.17 m/s Box, +1.90 m/s Vietnam) and triggered the extremes veto; gfs_ml2 leaves wind identical to raw GFS. Never use station-like wind for storm hazard communication.',
    caveatVnWindLabel: 'Vietnam wind sample (7 airports):',
    caveatVnWindBody:
      'Vietnam 10m wind test evaluation rests on only 7 ICAO airports (WMO SYNOP wind paused after March 2026), although 32 Vietnam stations participated in 2022–2024 training.',
    caveatGfsV16Label: 'GFS v16-era training regime:',
    caveatGfsV16Body:
      'Trained on NOAA GFS v16-era runs (2022–2024); accuracy may change after NOAA GFS v17 (planned, date unconfirmed).',
    gfsMl2ModelTag: 'Physics + ML correction (station-trained)',
    gfsMl2ScopeNote:
      '2m temperature corrected on SE Asia land within 300–500 km of training stations (all 4 GFS cycles & 3-hourly valid hours). Wind, clouds, precipitation, and pressure remain unmodified GFS (wind failed the strongest-5% veto).',
    gfsMl2StripNote: 'T2m land 300–500 km · Wind = GFS',
    stratHeading: 'Exploratory Stratified Check — v2 vs v1 by Validated Domain, Cycle & Valid Hour (S2 Unseen T2m)',
    stratBadge: 'Exploratory — not part of the pre-registered decision; no product change',
    stratSummary: (domLabel, activeDelta, activeDayCi, offDelta) =>
      `On unseen stations (${domLabel}), GFS-ML v2 is closer to station observations than GFS-ML v1 overall mainly because v2 works at all hours where v1 is switched off or attenuated (${offDelta}). Inside v1's validated domain (00Z/12Z valid hours, lead ≥ 12 h), v2 does not beat v1: v2 − v1 is ${activeDelta} (day CI ${activeDayCi}).`,
    stratV1StrongerNote:
      'GFS-ML v1 is statistically closer to station observations than v2 even on the wider dual CI at 12Z valid hour (19:00 ICT) in Vietnam (+0.125 [+0.076, +0.191] °C), on the 12Z cycle in Vietnam (+0.072 [+0.045, +0.097] °C), and on 00Z-cycle 12Z valid hour (+0.130 [+0.038, +0.202] °C Box; +0.203 [+0.097, +0.322] °C Vietnam). On 00Z common samples, ECMWF IFS and AIFS remain closer than v2 across the box.',
    stratFutureHeading: 'Options for a later version (products unchanged here):',
    stratFutureOptions: [
      'Valid-hour routing: use v1 (or a blend) at 00Z/12Z leads ≥ 12 h and v2 at all other hours/leads, gated on a fresh holdout window.',
      'Retrain v2 with a denser init-date stride (e.g., 4-day stride matching v1’s 273 train dates instead of M7’s 55 dates) or ERA5 residual stacking.',
    ],
    stratColSlice: 'Stratum (S2 Unseen T2m)',
    stratRowV1Active: '(a) v1 fully active (00Z/12Z, ≥12h)',
    stratRowV1Off: '(b) v1 partly/fully off (all other)',
    stratRowCycle: (c) => `Init cycle ${c}`,
    stratRowValidHour: (h) => `Valid hour ${h}`,
  },
  vi: {
    sectionTitle: 'Mốc 7 — Kiểm định hiệu chỉnh huấn luyện theo trạm, đa chu kỳ (GFS-ML v2)',
    sectionSubtitle:
      'LightGBM huấn luyện trực tiếp trên trạm NOAA GHCNh giai đoạn 2022–2024 với cả 4 chu kỳ GFS (00/06/12/18Z) + bước 3 giờ. Đánh giá trên 125 ngày kiểm tra với kiểm chứng chéo không gian 5 khối (vùng đệm 100 km) và CI 95% kép theo ngày & khối không gian.',
    notAvailable: 'Chưa có báo cáo kiểm định Mốc 7 huấn luyện theo trạm.',
    gateT2mPass: 'Nhiệt độ 2m → ĐÃ TÍCH HỢP (gfs_ml2, chỉ đất liền, 300–500 km)',
    gateT2mFail: 'Nhiệt độ 2m → KHÔNG TÍCH HỢP',
    gateWindPass: 'Gió 10m → ĐÃ TÍCH HỢP (chỉ gió kiểu trạm)',
    gateWindFail: 'Gió 10m → KHÔNG TÍCH HỢP (phủ quyết: top 5% gió mạnh & chiều VN)',
    varTemp: 'Nhiệt độ 2m (hiệu chỉnh độ cao 6,5 K/km)',
    varWind: 'Tốc độ gió 10m',
    domBox: 'Toàn vùng ĐNA (0–30°B, 90–130°Đ)',
    domVietnam: 'Tập con Việt Nam',
    colScenario: 'Kịch bản',
    colModel: 'Mô hình',
    colRmse: 'RMSE',
    colMae: 'MAE',
    colBias: 'Độ lệch',
    colDualCi: 'M7 − Mốc (CI 95% rộng hơn)',
    s1Heading: 'S1 — Trạm đã biết, thời gian tương lai (125 ngày kiểm tra, cả 4 chu kỳ)',
    s2Heading: 'S2 — Trạm chưa thấy, thời gian tương lai (Cổng chính · CV 5 khối đệm 100 km)',
    scenarioS1Label: 'S1 (Đã biết)',
    scenarioS2Label: 'S2 (Chưa thấy)',
    modelRawGfs: 'GFS thô',
    modelV1: 'GFS-ML v1 (CNN theo ERA5)',
    modelStationCal: 'GFS hiệu chỉnh trạm (trạm×tháng×giờ)',
    modelIdw: 'Chuyển dịch không gian IDW (5 trạm gần)',
    modelM7: 'M7 LightGBM (Huấn luyện trạm)',
    modelIfs00z: 'ECMWF IFS (mẫu chung 00Z)',
    modelAifs00z: 'ECMWF AIFS (mẫu chung 00Z)',
    modelEra500z: 'Tái phân tích ERA5 (chỉ tham chiếu 00Z)',
    dualCiFootnote:
      'Δ âm = M7 sát quan trắc trạm đo hơn. Cổng quyết định dùng khoảng tin cậy 95% rộng hơn giữa bootstrap 2.000 lần theo ngày và theo 5 khối không gian.',
    common00zHeading: 'Đối chiếu mẫu chung 00Z (hạn 12–120h nơi có IFS/AIFS/ERA5)',
    common00zNote:
      'Chỉ đối chiếu trên mẫu chung 00Z; bảng này trình bày chênh lệch RMSE tại trạm và không xếp hạng GFS-ML v2 vượt ECMWF IFS hay AIFS. ERA5 chỉ đóng vai trò tái phân tích tham chiếu, không phải chân lý mặt đất.',
    lstChartTitle: (v, d) => `RMSE theo Giờ Mặt Trời Địa Phương (S2 Chưa thấy · ${v} · ${d})`,
    lstChartCaption:
      'GFS-ML v1 cố ý tắt tại 06Z/18Z (13:00/01:00 ICT); M7 hiệu chỉnh trọn chu kỳ ngày đêm bao gồm nắng nóng buổi chiều (12–16 giờ mặt trời).',
    distChartTitle: (v) => `Sai số S2 theo khoảng cách tới trạm huấn luyện gần nhất (${v})`,
    distChartCaption: (innerKm, outerKm) =>
      `Mọi trạm S2 giữ lại cách trạm huấn luyện ≥100 km. Bán kính chuyển mượt về GFS khi suy luận bản đồ đặt ở ${innerKm}–${outerKm} km.`,
    mapTitle: (v, n) => `Bản đồ cải thiện S2 theo từng trạm (${v} · ${n} trạm)`,
    mapLegendBetter: 'Sát trạm hơn (M7 < GFS thô)',
    mapLegendWorse: 'Kém hơn GFS thô',
    op30dHeading: 'Kiểm tra vận hành ~30 ngày gần nhất (cả 4 chu kỳ + khung 3 giờ)',
    op30dDegradNone: 'Không có suy giảm có ý nghĩa thống kê tại bất kỳ khung giờ nào trong 8 giờ (00Z..21Z).',
    unetHeading: 'So sánh tùy chọn trên GPU — U-Net giám sát thưa (AMP float16)',
    unetNote: (vram) =>
      `CV không gian 5 khối trên GPU 4 GB (VRAM đỉnh ${vram.toFixed(0)} MB): LightGBM vượt U-Net giám sát thưa trên cả toàn vùng và Việt Nam ở trạm chưa thấy.`,
    vetoFailuresHeading: 'Các điều kiện phủ quyết bị kích hoạt (Lý do không tích hợp gió)',
    caveatsHeading: 'Phạm vi & Lưu ý Mốc 7',
    caveatLandLabel: 'Chỉ đất liền & bán kính hỗ trợ:',
    caveatLandBody:
      'Hiệu chỉnh nhiệt độ gfs_ml2 chỉ áp dụng trên ô đất liền (chuyển mượt theo tỷ lệ đất 0,2→0,5) và mờ dần về GFS nguyên bản ngoài bán kính 300–500 km quanh trạm huấn luyện.',
    caveatRepLabel: 'Tính đại diện ô lưới so với điểm đo:',
    caveatRepBody:
      'Mục tiêu huấn luyện trừ độ lệch độ cao thủy tĩnh 6,5 K/km từ GFS sang từng trạm để khi hiển thị bản đồ chỉ cộng trực tiếp hiệu chỉnh vào nhiệt độ ô lưới mà không cần bù độ cao.',
    caveatWindLabel: 'Không tích hợp gió (gió kiểu trạm bị che chắn):',
    caveatWindBody:
      'Gió huấn luyện theo trạm làm suy giảm mạnh top 5% gió quan trắc lớn nhất (+1,17 m/s toàn vùng, +1,90 m/s Việt Nam) và vi phạm điều kiện phủ quyết cực trị; gfs_ml2 giữ nguyên gió GFS. Tuyệt đối không dùng gió kiểu trạm cho truyền thông cảnh báo bão.',
    caveatVnWindLabel: 'Mẫu gió Việt Nam (7 sân bay):',
    caveatVnWindBody:
      'Kiểm tra gió 10m tại Việt Nam chỉ dựa trên 7 sân bay ICAO (trạm SYNOP ngừng cập nhật gió trên GHCNh sau tháng 3/2026), dù 32 trạm Việt Nam tham gia huấn luyện giai đoạn 2022–2024.',
    caveatGfsV16Label: 'Dữ liệu huấn luyện thời kỳ GFS v16:',
    caveatGfsV16Body:
      'Huấn luyện trên dữ liệu GFS v16 (2022–2024); độ sát trạm có thể thay đổi khi NOAA triển khai GFS v17 (đang kế hoạch, chưa chốt ngày).',
    gfsMl2ModelTag: 'Vật lý + Hiệu chỉnh ML (huấn luyện trạm)',
    gfsMl2ScopeNote:
      'Hiệu chỉnh nhiệt độ 2 m trên đất liền Đông Nam Á trong bán kính 300–500 km quanh trạm huấn luyện (cả 4 chu kỳ GFS & bước 3 giờ). Gió, mây, mưa và khí áp giữ nguyên GFS (gió vi phạm phủ quyết top 5% gió mạnh).',
    gfsMl2StripNote: 'T2m đất liền 300–500 km · Gió = GFS',
    stratHeading: 'Phân tích phân tầng thăm dò — v2 so với v1 theo miền hiệu lực, chu kỳ & giờ hiệu lực (S2 T2m)',
    stratBadge: 'Phân tích thăm dò — không thuộc cổng quyết định đăng ký trước; không thay đổi sản phẩm',
    stratSummary: (domLabel, activeDelta, activeDayCi, offDelta) =>
      `Trên các trạm chưa thấy (${domLabel}), GFS-ML v2 sát quan trắc trạm hơn GFS-ML v1 nhìn chung chủ yếu vì v2 hoạt động ở mọi khung giờ nơi v1 bị tắt hoặc giảm trọng số (${offDelta}). Trong miền đã kiểm định của v1 (giờ hiệu lực 00Z/12Z, hạn ≥ 12 giờ), v2 không vượt v1: chênh lệch v2 − v1 là ${activeDelta} (CI theo ngày ${activeDayCi}).`,
    stratV1StrongerNote:
      'GFS-ML v1 sát quan trắc trạm hơn v2 có ý nghĩa thống kê ngay cả theo CI kép rộng hơn tại giờ hiệu lực 12Z (19:00 ICT) ở Việt Nam (+0,125 [+0,076, +0,191] °C), chu kỳ 12Z ở Việt Nam (+0,072 [+0,045, +0,097] °C) và mẫu chung 00Z tại 12Z (+0,130 [+0,038, +0,202] °C toàn vùng; +0,203 [+0,097, +0,322] °C Việt Nam). Trên mẫu chung 00Z, ECMWF IFS và AIFS vẫn sát trạm hơn v2 trên toàn vùng.',
    stratFutureHeading: 'Hướng cải tiến cho phiên bản sau (giữ nguyên sản phẩm hiện tại):',
    stratFutureOptions: [
      'Định tuyến theo giờ hiệu lực: dùng v1 (hoặc pha trộn) tại 00Z/12Z hạn ≥ 12 giờ và v2 ở các giờ/hạn còn lại, kiểm định trên tập giữ lại mới.',
      'Huấn luyện lại v2 với bước ngày khởi tạo dày hơn (ví dụ bước 4 ngày ~273 ngày giống v1 thay vì 55 ngày) hoặc xếp tầng phần dư trên ERA5.',
    ],
    stratColSlice: 'Phân tầng (S2 Trạm chưa thấy)',
    stratRowV1Active: '(a) v1 hoạt động đủ (00Z/12Z, ≥12h)',
    stratRowV1Off: '(b) v1 tắt/giảm (mọi giờ & hạn khác)',
    stratRowCycle: (c) => `Chu kỳ khởi tạo ${c}`,
    stratRowValidHour: (h) => `Giờ hiệu lực ${h}`,
  },
};

const M7_SIMPLIFIED_COASTS: readonly (readonly [number, number][])[] = [
  [
    [90, 22], [92.3, 21], [94.3, 18.2], [94.8, 16.0], [97.6, 16.5], [98.5, 13.5],
    [98.4, 9.5], [100.3, 5.5], [103.8, 1.3], [104.2, 2.5], [103.3, 4.5], [102.2, 6.2],
    [100.1, 8.2], [99.8, 12.8], [100.8, 13.5], [102.8, 11.8], [104.5, 10.4],
    [105.0, 8.6], [106.7, 10.4], [109.2, 12.2], [109.3, 13.8], [108.3, 16.1],
    [106.6, 17.5], [105.7, 19.6], [106.8, 20.9], [108.1, 21.5], [110.3, 20.3],
    [113.5, 22.2], [116.8, 23.4], [119.5, 25.5], [121.8, 29.8],
  ],
  [[108.7, 19.2], [109.8, 20.0], [111.0, 19.8], [110.4, 18.4], [109.0, 18.3], [108.7, 19.2]],
  [[120.2, 22.0], [120.1, 23.5], [121.5, 25.2], [121.9, 24.4], [121.2, 22.7], [120.2, 22.0]],
  [[120.0, 14.5], [120.4, 18.4], [122.2, 18.5], [122.5, 15.8], [124.0, 13.0], [122.0, 13.8], [120.0, 14.5]],
  [[95.3, 5.5], [98.7, 3.6], [101.8, 1.5], [104.2, 0.0]],
  [[109.0, 1.5], [114.5, 4.5], [117.0, 6.9], [118.8, 5.2], [117.6, 1.0]],
];

function fmtNum(v: number | null | undefined, digits = 3, signed = false): string {
  if (v === null || v === undefined || Number.isNaN(v)) return '—';
  const sign = signed && v > 0 ? '+' : '';
  return `${sign}${v.toFixed(digits)}`;
}

function fmtDualCi(ci: StationM7DualCi | undefined): string {
  if (!ci || ci.point === null || ci.ci95Low === null || ci.ci95High === null) return '—';
  const cls = ci.excludesZeroBelow ? 'tr-sig-good' : ci.excludesZeroAbove ? 'tr-sig-bad' : '';
  const txt = `${fmtNum(ci.point, 3, true)} [${fmtNum(ci.ci95Low, 3, true)}, ${fmtNum(ci.ci95High, 3, true)}]`;
  return cls ? `<span class="${cls}">${escapeHtml(txt)}</span>` : escapeHtml(txt);
}

function renderM7LstChartSvg(
  vrep: StationM7VariableReport,
  domain: 'box' | 'vietnam',
  unit: string,
  title: string,
  caption: string,
): string {
  const bins = vrep.diagnostics.byLocalSolarHour3h;
  if (!bins || bins.length === 0) return '';

  const W = 440;
  const H = 196;
  const padL = 40;
  const padR = 14;
  const padT = 22;
  const padB = 34;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  const series = [
    { key: 'raw_gfs' as const, label: 'Raw GFS', color: '#38bdf8', dash: '' },
    { key: 'gfs_ml_v1' as const, label: 'GFS-ML v1', color: '#34d399', dash: '4,3' },
    { key: 'm7_lgbm' as const, label: 'M7 LGBM', color: '#fb7185', dash: '' },
  ];

  const vals: number[] = [];
  for (const b of bins) {
    for (const s of series) {
      const r = b[domain][s.key]?.rmse;
      if (typeof r === 'number' && Number.isFinite(r)) vals.push(r);
    }
  }
  if (vals.length === 0) return '';
  const minY = Math.max(0, Math.floor((Math.min(...vals) - 0.15) * 4) / 4);
  const maxY = Math.ceil((Math.max(...vals) + 0.15) * 4) / 4;
  const spanY = Math.max(0.25, maxY - minY);

  const xFor = (i: number) => padL + ((i + 0.5) / bins.length) * plotW;
  const yFor = (v: number) => padT + plotH - ((v - minY) / spanY) * plotH;

  // Highlight afternoon heat window (12-15 LST bin = index 4)
  const aftX = padL + (4 / bins.length) * plotW;
  const aftW = plotW / bins.length;

  const gridLines = [0, 0.5, 1]
    .map((f) => {
      const y = padT + plotH * (1 - f);
      const val = minY + spanY * f;
      return `
        <line x1="${padL}" y1="${y.toFixed(1)}" x2="${W - padR}" y2="${y.toFixed(1)}" stroke="rgba(148,163,184,0.16)" stroke-width="1"/>
        <text x="${padL - 5}" y="${(y + 3).toFixed(1)}" text-anchor="end" fill="#94a3b8" font-size="9">${val.toFixed(2)}</text>
      `;
    })
    .join('');

  const xLabels = bins
    .map(
      (b, i) =>
        `<text x="${xFor(i).toFixed(1)}" y="${H - 12}" text-anchor="middle" fill="#94a3b8" font-size="8.5">${escapeHtml(b.label)}</text>`,
    )
    .join('');

  const linesSvg = series
    .map((s) => {
      const pts: string[] = [];
      const dots: string[] = [];
      bins.forEach((b, i) => {
        const v = b[domain][s.key]?.rmse;
        if (typeof v !== 'number' || !Number.isFinite(v)) return;
        const x = xFor(i).toFixed(1);
        const y = yFor(v).toFixed(1);
        pts.push(`${x},${y}`);
        dots.push(
          `<circle cx="${x}" cy="${y}" r="2.8" fill="${s.color}"><title>${escapeHtml(s.label)} (${b.label} LST): ${v.toFixed(3)} ${escapeHtml(unit)}</title></circle>`,
        );
      });
      return `
        <polyline fill="none" stroke="${s.color}" stroke-width="2" ${s.dash ? `stroke-dasharray="${s.dash}"` : ''} points="${pts.join(' ')}"/>
        ${dots.join('')}
      `;
    })
    .join('');

  const legendSvg = series
    .map((s, idx) => {
      const lx = padL + idx * 108;
      return `
        <line x1="${lx}" y1="10" x2="${lx + 14}" y2="10" stroke="${s.color}" stroke-width="2" ${s.dash ? `stroke-dasharray="${s.dash}"` : ''}/>
        <text x="${lx + 18}" y="13" fill="#cbd5e1" font-size="9.5">${escapeHtml(s.label)}</text>
      `;
    })
    .join('');

  return `
    <div class="lab-chart-card">
      <div class="lab-chart-header">
        <span class="lab-chart-title">${escapeHtml(title)}</span>
        <span class="lab-chart-unit">RMSE (${escapeHtml(unit)})</span>
      </div>
      <svg class="lab-svg" viewBox="0 0 ${W} ${H}" role="img" aria-label="${escapeHtml(title)}">
        <rect x="${aftX.toFixed(1)}" y="${padT}" width="${aftW.toFixed(1)}" height="${plotH}" fill="rgba(251,113,133,0.10)"/>
        ${gridLines}
        ${xLabels}
        ${linesSvg}
        ${legendSvg}
      </svg>
      <p class="lab-caveat">${escapeHtml(caption)}</p>
    </div>
  `;
}

function renderM7DistanceChartSvg(
  vrep: StationM7VariableReport,
  unit: string,
  title: string,
  caption: string,
): string {
  const bins = vrep.diagnostics.byDistanceToNearestTrainKm;
  if (!bins || bins.length === 0) return '';

  const W = 440;
  const H = 192;
  const padL = 40;
  const padR = 14;
  const padT = 22;
  const padB = 34;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  const series = [
    { key: 'raw_gfs' as const, label: 'Raw GFS', color: '#38bdf8' },
    { key: 'idw_spatial' as const, label: 'IDW 5-NN', color: '#f472b6' },
    { key: 'm7_lgbm' as const, label: 'M7 LGBM', color: '#fb7185' },
  ];

  const vals: number[] = [];
  for (const b of bins) {
    for (const s of series) {
      const r = b[s.key]?.rmse;
      if (typeof r === 'number' && Number.isFinite(r)) vals.push(r);
    }
  }
  if (vals.length === 0) return '';
  const minY = Math.max(0, Math.floor((Math.min(...vals) - 0.15) * 4) / 4);
  const maxY = Math.ceil((Math.max(...vals) + 0.15) * 4) / 4;
  const spanY = Math.max(0.25, maxY - minY);

  const grpW = plotW / bins.length;
  const barW = Math.min(18, (grpW - 14) / series.length);
  const yFor = (v: number) => padT + plotH - ((v - minY) / spanY) * plotH;

  const gridLines = [0, 0.5, 1]
    .map((f) => {
      const y = padT + plotH * (1 - f);
      const val = minY + spanY * f;
      return `
        <line x1="${padL}" y1="${y.toFixed(1)}" x2="${W - padR}" y2="${y.toFixed(1)}" stroke="rgba(148,163,184,0.16)" stroke-width="1"/>
        <text x="${padL - 5}" y="${(y + 3).toFixed(1)}" text-anchor="end" fill="#94a3b8" font-size="9">${val.toFixed(2)}</text>
      `;
    })
    .join('');

  const barsSvg = bins
    .map((b, bi) => {
      const cx = padL + (bi + 0.5) * grpW;
      const startX = cx - (series.length * barW) / 2;
      const rectHtml = series
        .map((s, si) => {
          const v = b[s.key]?.rmse;
          if (typeof v !== 'number' || !Number.isFinite(v)) return '';
          const y = yFor(v);
          const h = Math.max(2, padT + plotH - y);
          return `<rect x="${(startX + si * barW).toFixed(1)}" y="${y.toFixed(1)}" width="${(barW - 2).toFixed(1)}" height="${h.toFixed(1)}" rx="2" fill="${s.color}" opacity="0.9"><title>${escapeHtml(s.label)} (${escapeHtml(b.label)}, n=${b.nStations}): ${v.toFixed(3)} ${escapeHtml(unit)}</title></rect>`;
        })
        .join('');
      return `
        ${rectHtml}
        <text x="${cx.toFixed(1)}" y="${H - 12}" text-anchor="middle" fill="#94a3b8" font-size="8.5">${escapeHtml(b.label)}</text>
      `;
    })
    .join('');

  const legendSvg = series
    .map((s, idx) => {
      const lx = padL + idx * 108;
      return `
        <rect x="${lx}" y="6" width="10" height="8" rx="1.5" fill="${s.color}"/>
        <text x="${lx + 14}" y="13" fill="#cbd5e1" font-size="9.5">${escapeHtml(s.label)}</text>
      `;
    })
    .join('');

  return `
    <div class="lab-chart-card">
      <div class="lab-chart-header">
        <span class="lab-chart-title">${escapeHtml(title)}</span>
        <span class="lab-chart-unit">RMSE (${escapeHtml(unit)})</span>
      </div>
      <svg class="lab-svg" viewBox="0 0 ${W} ${H}" role="img" aria-label="${escapeHtml(title)}">
        ${gridLines}
        ${barsSvg}
        ${legendSvg}
      </svg>
      <p class="lab-caveat">${escapeHtml(caption)}</p>
    </div>
  `;
}

function renderM7StationMapSvg(
  rows: StationM7PerStationRow[],
  unit: string,
  title: string,
  betterLabel: string,
  worseLabel: string,
): string {
  if (!rows || rows.length === 0) return '';
  const W = 440;
  const H = 264;
  const padL = 30;
  const padT = 12;
  const plotW = 396;
  const plotH = 224;

  const proj = (lon: number, lat: number) => ({
    x: padL + ((Math.max(90, Math.min(130, lon)) - 90) / 40) * plotW,
    y: padT + ((30 - Math.max(0, Math.min(30, lat))) / 30) * plotH,
  });

  const coastsSvg = M7_SIMPLIFIED_COASTS.map((poly) => {
    const pts = poly.map(([lo, la]) => {
      const p = proj(lo, la);
      return `${p.x.toFixed(1)},${p.y.toFixed(1)}`;
    });
    return `<polyline fill="none" stroke="rgba(148,163,184,0.32)" stroke-width="1" points="${pts.join(' ')}"/>`;
  }).join('');

  const dotsSvg = rows
    .map((st) => {
      const p = proj(st.lon, st.lat);
      const d = st.deltaVsRaw ?? 0;
      const color = d <= -0.25 ? '#10b981' : d < 0 ? '#38bdf8' : d < 0.15 ? '#f59e0b' : '#ef4444';
      const r = st.isVietnam ? 3.4 : 2.5;
      const stroke = st.isVietnam ? '#f8fafc' : 'rgba(15,23,42,0.75)';
      return `<circle cx="${p.x.toFixed(1)}" cy="${p.y.toFixed(1)}" r="${r}" fill="${color}" stroke="${stroke}" stroke-width="${st.isVietnam ? 1 : 0.6}"><title>${escapeHtml(st.name)} (${escapeHtml(st.country)}) · dist=${st.distNearestTrainKm} km · Raw ${fmtNum(st.rawRmse)} → M7 ${fmtNum(st.m7Rmse)} ${escapeHtml(unit)} (${fmtNum(st.deltaVsRaw, 3, true)})</title></circle>`;
    })
    .join('');

  return `
    <div class="lab-chart-card">
      <div class="lab-chart-header">
        <span class="lab-chart-title">${escapeHtml(title)}</span>
        <span class="lab-chart-unit">M7 − Raw (${escapeHtml(unit)})</span>
      </div>
      <svg class="lab-svg" viewBox="0 0 ${W} ${H}" role="img" aria-label="${escapeHtml(title)}">
        <rect x="${padL}" y="${padT}" width="${plotW}" height="${plotH}" fill="rgba(15,23,42,0.55)" stroke="rgba(148,163,184,0.28)" stroke-width="1"/>
        ${coastsSvg}
        ${dotsSvg}
        <text x="${padL}" y="${H - 8}" fill="#10b981" font-size="9">● ${escapeHtml(betterLabel)}</text>
        <text x="${W - 14}" y="${H - 8}" text-anchor="end" fill="#ef4444" font-size="9">● ${escapeHtml(worseLabel)}</text>
      </svg>
    </div>
  `;
}

export function renderM7StationCheckSection(
  report: StationM7EvaluationResponse | null,
  locale: NearLocale,
  state: M7StationViewState,
): string {
  const t = M7_I18N[locale];
  const s = APP_I18N[locale];
  if (!report) {
    return `
      <section class="training-report-section m7-station-section" id="m7-station-section" aria-label="${escapeHtml(t.sectionTitle)}">
        <div class="tr-header">
          <h3 class="tr-title">${escapeHtml(t.sectionTitle)}</h3>
        </div>
        <div class="lab-empty-chart">${escapeHtml(t.notAvailable)}</div>
      </section>
    `;
  }

  const vrep = report.variables[state.variable] ?? report.variables.t2m;
  if (!vrep) return '';

  const unit = state.variable === 't2m' ? '°C' : 'm/s';
  const varLabel = state.variable === 't2m' ? t.varTemp : t.varWind;
  const domLabel = state.domain === 'box' ? t.domBox : t.domVietnam;

  const s1Dom = vrep.s1[state.domain];
  const s2Dom = vrep.s2[state.domain];

  const t2mPass = report.gateSummary.t2mDecision === 'INTEGRATE';
  const windPass = report.gateSummary.windDecision === 'INTEGRATE';

  const makeRow = (
    scLabel: string,
    mLabel: string,
    m: { rmse: number | null; mae: number | null; bias: number | null } | undefined,
    ciHtml: string,
    highlight = false,
  ): string => `
    <tr class="${highlight ? 'tr-row-highlight' : ''}">
      <td>${escapeHtml(scLabel)}</td>
      <td>${escapeHtml(mLabel)}</td>
      <td>${fmtNum(m?.rmse)}</td>
      <td>${fmtNum(m?.mae)}</td>
      <td>${fmtNum(m?.bias, 3, true)}</td>
      <td>${ciHtml}</td>
    </tr>
  `;

  const refLabel = locale === 'vi' ? 'mốc' : 'ref';
  const s1Rows = [
    makeRow(t.scenarioS1Label, t.modelRawGfs, s1Dom.models.raw_gfs, fmtDualCi(s1Dom.pairedBootstrapCIs.m7_minus_raw_gfs)),
    makeRow(t.scenarioS1Label, t.modelV1, s1Dom.models.gfs_ml_v1, fmtDualCi(s1Dom.pairedBootstrapCIs.m7_minus_gfs_ml_v1)),
    makeRow(
      t.scenarioS1Label,
      t.modelStationCal,
      s1Dom.models.station_cal_gfs,
      fmtDualCi(s1Dom.pairedBootstrapCIs.m7_minus_station_cal_gfs),
    ),
    makeRow(t.scenarioS1Label, t.modelM7, s1Dom.models.m7_lgbm, refLabel, true),
  ].join('');

  const s2Rows = [
    makeRow(t.scenarioS2Label, t.modelRawGfs, s2Dom.models.raw_gfs, fmtDualCi(s2Dom.pairedBootstrapCIs.m7_minus_raw_gfs)),
    makeRow(t.scenarioS2Label, t.modelV1, s2Dom.models.gfs_ml_v1, fmtDualCi(s2Dom.pairedBootstrapCIs.m7_minus_gfs_ml_v1)),
    makeRow(t.scenarioS2Label, t.modelIdw, s2Dom.models.idw_spatial, fmtDualCi(s2Dom.pairedBootstrapCIs.m7_minus_idw_spatial)),
    makeRow(t.scenarioS2Label, t.modelM7, s2Dom.models.m7_lgbm, refLabel, true),
  ].join('');

  // Common-sample 00Z IFS / AIFS / ERA5 table in S2
  const cs = s2Dom.commonSample00Z ?? {};
  const commonRows = (
    [
      ['ifs', t.modelIfs00z],
      ['aifs', t.modelAifs00z],
      ['era5_ref', t.modelEra500z],
    ] as const
  )
    .filter(([k]) => Boolean(cs[k]))
    .map(([k, label]) => {
      const entry = cs[k]!;
      return `
        <tr>
          <td>${escapeHtml(label)}</td>
          <td>${fmtNum(entry.refMetrics.rmse)}</td>
          <td>${fmtNum(entry.m7OnCommon.rmse)}</td>
          <td>${fmtDualCi(entry.m7MinusRefCi)}</td>
        </tr>
      `;
    })
    .join('');

  const commonTableHtml = commonRows
    ? `
      <div class="tr-drift-box">
        <div class="tr-drift-title">${escapeHtml(t.common00zHeading)}</div>
        <p class="lab-caveat">${escapeHtml(t.common00zNote)}</p>
        <div class="tr-table-wrap">
          <table class="tr-table">
            <thead>
              <tr>
                <th>${escapeHtml(t.colModel)}</th>
                <th>${escapeHtml(locale === 'vi' ? 'RMSE mốc' : 'Ref RMSE')} (${escapeHtml(unit)})</th>
                <th>M7 S2 RMSE</th>
                <th>${escapeHtml(locale === 'vi' ? 'M7 − Mốc (CI 95%)' : 'M7 − Ref (95% CI)')}</th>
              </tr>
            </thead>
            <tbody>${commonRows}</tbody>
          </table>
        </div>
      </div>
    `
    : '';

  const vetoHtml =
    vrep.gate.vetoFailures.length > 0
      ? `
        <div class="lab-warning-banner" role="status">
          <strong>${escapeHtml(t.vetoFailuresHeading)}:</strong>
          <ul class="tr-drift-list">
            ${vrep.gate.vetoFailures.map((r) => `<li>${escapeHtml(r)}</li>`).join('')}
          </ul>
        </div>
      `
      : '';

  const op = vrep.operational30dCheck;
  const opHtml =
    op?.available && op.box && op.vietnam
      ? `
        <div class="tr-drift-box">
          <div class="tr-drift-title">${escapeHtml(t.op30dHeading)}</div>
          <p class="lab-caveat">${escapeHtml(op.window ?? '')}</p>
          <ul class="tr-drift-list">
            <li><strong>${escapeHtml(t.domBox)}:</strong> Raw ${fmtNum(op.box.raw_gfs.rmse)} → v1 ${fmtNum(op.box.gfs_ml_v1.rmse)} → <strong>M7 ${fmtNum(op.box.m7_lgbm.rmse)} ${escapeHtml(unit)}</strong> · Δ ${fmtDualCi(op.box.m7MinusRawCi)}</li>
            <li><strong>${escapeHtml(t.domVietnam)}:</strong> Raw ${fmtNum(op.vietnam.raw_gfs.rmse)} → v1 ${fmtNum(op.vietnam.gfs_ml_v1.rmse)} → <strong>M7 ${fmtNum(op.vietnam.m7_lgbm.rmse)} ${escapeHtml(unit)}</strong> · Δ ${fmtDualCi(op.vietnam.m7MinusRawCi)}</li>
            ${
              op.threeHourlyFramesOnly
                ? `<li><strong>03/09/15/21Z (3h):</strong> Raw ${fmtNum(op.threeHourlyFramesOnly.raw_gfs.rmse)} → v1 ${fmtNum(op.threeHourlyFramesOnly.gfs_ml_v1.rmse)} → <strong>M7 ${fmtNum(op.threeHourlyFramesOnly.m7_lgbm.rmse)} ${escapeHtml(unit)}</strong> · Δ ${fmtDualCi(op.threeHourlyFramesOnly.m7MinusRawCi)}</li>`
                : ''
            }
          </ul>
          <p class="lab-caveat">${
            op.degradationsDetected && op.degradationsDetected.length > 0
              ? escapeHtml(op.degradationsDetected.join(' · '))
              : escapeHtml(t.op30dDegradNone)
          }</p>
        </div>
      `
      : '';

  const unet = report.sparseUnetComparison;
  const unetVar = unet?.variables?.[state.variable];
  const unetHtml =
    unet && unetVar
      ? `
        <div class="tr-drift-box">
          <div class="tr-drift-title">${escapeHtml(t.unetHeading)}</div>
          <p class="lab-caveat">${escapeHtml(t.unetNote(unet.peakVramMB))}</p>
          <p class="lab-caveat">Box S2: Raw ${fmtNum(unetVar.s2BoxRawRmse)} · Sparse U-Net ${fmtNum(unetVar.s2BoxUnetRmse)} · LightGBM ${fmtNum(unetVar.s2BoxLgbmRmse)} ${escapeHtml(unit)} | Vietnam S2: Raw ${fmtNum(unetVar.s2VietnamRawRmse)} · Sparse U-Net ${fmtNum(unetVar.s2VietnamUnetRmse)} · LightGBM ${fmtNum(unetVar.s2VietnamLgbmRmse)} ${escapeHtml(unit)}</p>
        </div>
      `
      : '';

  const mapStations =
    state.domain === 'vietnam'
      ? vrep.diagnostics.perStationS2.filter((r) => r.isVietnam)
      : vrep.diagnostics.perStationS2;

  const strat = state.variable === 't2m' ? report.exploratoryStratifiedT2m : null;
  let stratifiedHtml = '';
  if (strat?.byV1Activity?.v1_fully_active && strat.byV1Activity.v1_partly_or_fully_off) {
    const actSlice = strat.byV1Activity.v1_fully_active[state.domain];
    const offSlice = strat.byV1Activity.v1_partly_or_fully_off[state.domain];
    const actCi = actSlice?.pairedBootstrapCIs?.m7_minus_v1;
    const offCi = offSlice?.pairedBootstrapCIs?.m7_minus_v1;
    const domDelta =
      state.domain === 'vietnam'
        ? strat.v1DomainVerdict?.vietnamDeltaM7MinusV1
        : strat.v1DomainVerdict?.boxDeltaM7MinusV1;

    const fmtPlainCi = (ci: StationM7DualCi | undefined): string =>
      ci && ci.point !== null && ci.ci95Low !== null && ci.ci95High !== null
        ? `${fmtNum(ci.point, 3, true)} [${fmtNum(ci.ci95Low, 3, true)}, ${fmtNum(ci.ci95High, 3, true)}] °C`
        : '—';

    const dayCiText =
      domDelta && domDelta.dayCi95Low !== null && domDelta.dayCi95High !== null
        ? `[${fmtNum(domDelta.dayCi95Low, 3, true)}, ${fmtNum(domDelta.dayCi95High, 3, true)}] °C`
        : '—';

    const makeStratRow = (
      label: string,
      slice: { models: Record<string, { rmse: number | null }>; pairedBootstrapCIs: Record<string, StationM7DualCi> } | undefined,
      highlight = false,
    ): string => {
      if (!slice) return '';
      return `
        <tr class="${highlight ? 'tr-row-highlight' : ''}">
          <td>${escapeHtml(label)}</td>
          <td>${fmtNum(slice.models.raw_gfs?.rmse)}</td>
          <td>${fmtNum(slice.models.gfs_ml_v1?.rmse)}</td>
          <td>${fmtNum(slice.models.m7_lgbm?.rmse)}</td>
          <td>${fmtDualCi(slice.pairedBootstrapCIs.m7_minus_v1)}</td>
        </tr>
      `;
    };

    const stratRows = [
      makeStratRow(t.stratRowV1Active, actSlice, true),
      makeStratRow(t.stratRowV1Off, offSlice, true),
      ...(['00Z', '06Z', '12Z', '18Z'] as const).map((c) =>
        makeStratRow(t.stratRowCycle(c), strat.byCycleUtc?.[c]?.[state.domain]),
      ),
      ...(['00Z', '06Z', '12Z', '18Z'] as const).map((h) =>
        makeStratRow(t.stratRowValidHour(h), strat.byValidHourUtc?.[h]?.[state.domain]),
      ),
    ].join('');

    stratifiedHtml = `
      <div class="tr-drift-box m7-stratified-box" data-m7-stratified="1" role="note">
        <div class="tr-drift-title">${escapeHtml(t.stratHeading)}</div>
        <p class="lab-caveat"><strong>${escapeHtml(t.stratBadge)}</strong></p>
        <p class="lab-caveat">${escapeHtml(
          t.stratSummary(domLabel, fmtPlainCi(actCi), dayCiText, fmtPlainCi(offCi)),
        )}</p>
        <p class="lab-caveat">${escapeHtml(t.stratV1StrongerNote)}</p>
        <div class="tr-table-wrap">
          <table class="tr-table" aria-label="${escapeHtml(t.stratHeading)}">
            <thead>
              <tr>
                <th>${escapeHtml(t.stratColSlice)}</th>
                <th>Raw</th>
                <th>v1</th>
                <th>v2</th>
                <th>v2 − v1 (95% CI)</th>
              </tr>
            </thead>
            <tbody>${stratRows}</tbody>
          </table>
        </div>
        <p class="lab-caveat"><strong>${escapeHtml(t.stratFutureHeading)}</strong></p>
        <ul class="tr-drift-list">
          ${t.stratFutureOptions.map((opt) => `<li>${escapeHtml(opt)}</li>`).join('')}
        </ul>
      </div>
    `;
  }

  return `
    <section class="training-report-section m7-station-section" id="m7-station-section" aria-label="${escapeHtml(t.sectionTitle)}">
      <div class="tr-header">
        <div class="tr-header-top">
          <h3 class="tr-title">${escapeHtml(t.sectionTitle)}</h3>
        </div>
        <p class="lab-caveat">${escapeHtml(t.sectionSubtitle)}</p>
        <div class="st-decision-badges">
          <span class="gate-badge ${t2mPass ? 'is-pass' : 'is-fail'}">${escapeHtml(t2mPass ? t.gateT2mPass : t.gateT2mFail)}</span>
          <span class="gate-badge ${windPass ? 'is-pass' : 'is-fail'}">${escapeHtml(windPass ? t.gateWindPass : t.gateWindFail)}</span>
        </div>
      </div>

      <div class="lab-controls-row">
        <label class="lab-control-field">
          <span>${escapeHtml(s.labVariable)}</span>
          <select id="m7-var-select" class="lab-select" aria-label="${escapeHtml(s.labVariable)}">
            <option value="t2m" ${state.variable === 't2m' ? 'selected' : ''}>${escapeHtml(t.varTemp)}</option>
            <option value="wind" ${state.variable === 'wind' ? 'selected' : ''}>${escapeHtml(t.varWind)}</option>
          </select>
        </label>
        <label class="lab-control-field">
          <span>${escapeHtml(s.labDomain)}</span>
          <select id="m7-dom-select" class="lab-select" aria-label="${escapeHtml(s.labDomain)}">
            <option value="box" ${state.domain === 'box' ? 'selected' : ''}>${escapeHtml(t.domBox)}</option>
            <option value="vietnam" ${state.domain === 'vietnam' ? 'selected' : ''}>${escapeHtml(t.domVietnam)}</option>
          </select>
        </label>
      </div>

      ${vetoHtml}

      <div class="tr-table-wrap">
        <table class="tr-table" aria-label="${escapeHtml(t.s2Heading)}">
          <thead>
            <tr>
              <th>${escapeHtml(t.colScenario)}</th>
              <th>${escapeHtml(t.colModel)}</th>
              <th>${escapeHtml(t.colRmse)} (${escapeHtml(unit)})</th>
              <th>${escapeHtml(t.colMae)}</th>
              <th>${escapeHtml(t.colBias)}</th>
              <th>${escapeHtml(t.colDualCi)}</th>
            </tr>
          </thead>
          <tbody>
            ${s2Rows}
            ${s1Rows}
          </tbody>
        </table>
      </div>
      <p class="lab-caveat">${escapeHtml(
        locale === 'vi'
          ? `S2: ${s2Dom.nStations} trạm, ${s2Dom.nDays} ngày, ${s2Dom.nPairs.toLocaleString()} cặp · S1: ${s1Dom.nStations} trạm, ${s1Dom.nPairs.toLocaleString()} cặp. `
          : `S2: n=${s2Dom.nStations} st, ${s2Dom.nDays} days, ${s2Dom.nPairs.toLocaleString()} pairs · S1: n=${s1Dom.nStations} st, ${s1Dom.nPairs.toLocaleString()} pairs. `,
      )}${escapeHtml(t.dualCiFootnote)}</p>

      ${commonTableHtml}
      ${stratifiedHtml}

      <div class="lab-charts-grid">
        ${renderM7LstChartSvg(vrep, state.domain, unit, t.lstChartTitle(varLabel, domLabel), t.lstChartCaption)}
        ${renderM7DistanceChartSvg(vrep, unit, t.distChartTitle(varLabel), t.distChartCaption(vrep.supportRadiusKm.innerKm, vrep.supportRadiusKm.outerKm))}
        ${renderM7StationMapSvg(mapStations, unit, t.mapTitle(varLabel, mapStations.length), t.mapLegendBetter, t.mapLegendWorse)}
      </div>

      ${opHtml}
      ${unetHtml}

      <div class="tr-drift-box st-notes-box" role="note">
        <div class="tr-drift-title">${escapeHtml(t.caveatsHeading)}</div>
        <ul class="tr-drift-list">
          <li><strong>${escapeHtml(t.caveatLandLabel)}</strong> ${escapeHtml(t.caveatLandBody)}</li>
          <li><strong>${escapeHtml(t.caveatRepLabel)}</strong> ${escapeHtml(t.caveatRepBody)}</li>
          <li><strong>${escapeHtml(t.caveatWindLabel)}</strong> ${escapeHtml(t.caveatWindBody)}</li>
          <li><strong>${escapeHtml(t.caveatVnWindLabel)}</strong> ${escapeHtml(t.caveatVnWindBody)}</li>
          <li><strong>${escapeHtml(t.caveatGfsV16Label)}</strong> ${escapeHtml(t.caveatGfsV16Body)}</li>
        </ul>
      </div>
    </section>
  `;
}
