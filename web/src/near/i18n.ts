import type { EventType } from '@disaster-globe/shared';
import type { CompassDirection } from './geo';
import type { HazardAlertLevel } from './relevanceConfig';

export type NearLocale = 'en' | 'vi';

export function detectDefaultLocale(navLang?: string | null): NearLocale {
  const lang = (navLang ?? (typeof navigator !== 'undefined' ? navigator.language : 'en') ?? 'en')
    .toLowerCase();
  return lang.startsWith('vi') ? 'vi' : 'en';
}

export interface NearStrings {
  tabLabel: string;
  panelTitle: string;
  privacyNote: string;
  locateMe: string;
  locating: string;
  pickOnGlobe: string;
  pickingActive: string;
  cancelPick: string;
  cityPlaceholder: string;
  cityLoading: string;
  cityNoMatch: string;
  cityLoadError: string;
  clearLocation: string;
  rememberDevice: string;
  forgetLocation: string;
  locationNotSet: string;
  locationHint: string;
  sourceGps: string;
  sourceGlobe: string;
  sourceCity: string;
  accuracyLabel: (kmText: string) => string;
  radiusLabel: string;
  notificationsToggle: string;
  notificationsDenied: string;
  notificationsUnsupported: string;
  levelLabel: Record<HazardAlertLevel, string>;
  noEventsHeading: (radiusKm: number) => string;
  safetyDisclaimer: string;
  heuristicNote: string;
  backToNearMe: string;
  weatherTitle: string;
  weatherPrecisionNote: string;
  weatherLoading: (loaded: number, total: number) => string;
  weatherUnavailable: string;
  weatherTemp: string;
  weatherWind: string;
  weatherPrecip: string;
  weatherNow: string;
  cycloneCurrent: string;
  cycloneApproach: string;
  cycloneOfficial: string;
  cycloneLocalWeatherAtApproach: string;
  toastNewAlertTitle: (count: number) => string;
  toastDismiss: string;
  toastOpenNearMe: string;
  geoErrDenied: string;
  geoErrTimeout: string;
  geoErrUnavailable: string;
  geoErrInsecure: string;
  geoErrUnsupported: string;
  compass: Record<CompassDirection, string>;
  typeName: Record<EventType, string>;
  formatAge: (ageMs: number) => string;
  formatSummaryLine: (params: {
    type: EventType;
    magnitude?: number | null;
    title: string;
    distanceKm: number;
    compass: CompassDirection;
    ageMs: number;
  }) => string;
}

const COMPASS_EN: Record<CompassDirection, string> = {
  N: 'N', NNE: 'NNE', NE: 'NE', ENE: 'ENE',
  E: 'E', ESE: 'ESE', SE: 'SE', SSE: 'SSE',
  S: 'S', SSW: 'SSW', SW: 'SW', WSW: 'WSW',
  W: 'W', WNW: 'WNW', NW: 'NW', NNW: 'NNW',
};

const COMPASS_VI: Record<CompassDirection, string> = {
  N: 'B', NNE: 'BĐB', NE: 'ĐB', ENE: 'ĐĐB',
  E: 'Đ', ESE: 'ĐĐN', SE: 'ĐN', SSE: 'NĐN',
  S: 'N', SSW: 'NTN', SW: 'TN', WSW: 'TTN',
  W: 'T', WNW: 'TTB', NW: 'TB', NNW: 'BTB',
};

const TYPE_EN: Record<EventType, string> = {
  earthquake: 'earthquake',
  cyclone: 'tropical cyclone',
  wildfire: 'wildfire',
  flood: 'flood',
  volcano: 'volcano',
  drought: 'drought',
  severe_storm: 'severe storm',
  dust_haze: 'dust/haze',
  landslide: 'landslide',
  sea_lake_ice: 'sea/lake ice',
  tsunami: 'tsunami',
  other: 'hazard',
};

const TYPE_VI: Record<EventType, string> = {
  earthquake: 'động đất',
  cyclone: 'bão nhiệt đới',
  wildfire: 'cháy rừng',
  flood: 'lũ lụt',
  volcano: 'núi lửa',
  drought: 'hạn hán',
  severe_storm: 'giông bão mạnh',
  dust_haze: 'bụi/mù',
  landslide: 'sạt lở đất',
  sea_lake_ice: 'băng biển/hồ',
  tsunami: 'sóng thần',
  other: 'thiên tai',
};

function formatAgeEn(ageMs: number): string {
  if (!Number.isFinite(ageMs) || ageMs < 0) return 'just now';
  const mins = Math.floor(ageMs / 60_000);
  if (mins < 2) return 'just now';
  if (mins < 60) return `${mins} m ago`;
  const hrs = Math.floor(mins / 60);
  if (hrs < 48) return `${hrs} h ago`;
  const days = Math.floor(hrs / 24);
  return `${days} d ago`;
}

function formatAgeVi(ageMs: number): string {
  if (!Number.isFinite(ageMs) || ageMs < 0) return 'vừa xong';
  const mins = Math.floor(ageMs / 60_000);
  if (mins < 2) return 'vừa xong';
  if (mins < 60) return `${mins} phút trước`;
  const hrs = Math.floor(mins / 60);
  if (hrs < 48) return `${hrs} giờ trước`;
  const days = Math.floor(hrs / 24);
  return `${days} ngày trước`;
}

export const NEAR_I18N: Record<NearLocale, NearStrings> = {
  en: {
    tabLabel: 'Near me',
    panelTitle: 'Near Me',
    privacyNote: 'Privacy: your location stays on this device and is never sent to any server.',
    locateMe: 'Locate me',
    locating: 'Locating…',
    pickOnGlobe: 'Pick on globe',
    pickingActive: 'Click any point on the globe…',
    cancelPick: 'Cancel pick',
    cityPlaceholder: 'Search city (e.g. Hanoi, Hà Nội, Tokyo)…',
    cityLoading: 'Loading offline city list…',
    cityNoMatch: 'No matching cities found.',
    cityLoadError: 'Offline city list unavailable right now.',
    clearLocation: 'Clear',
    rememberDevice: 'Remember my location on this device',
    forgetLocation: 'Forget location',
    locationNotSet: 'Location not set',
    locationHint: 'Use Locate me, click Pick on globe, or search an offline city to check nearby hazards.',
    sourceGps: 'Browser GPS',
    sourceGlobe: 'Picked on globe',
    sourceCity: 'Offline city',
    accuracyLabel: (kmText) => `Accuracy ±${kmText}`,
    radiusLabel: 'Radius',
    notificationsToggle: 'Browser alerts for new Watch / Close',
    notificationsDenied: 'Browser notifications blocked in site settings.',
    notificationsUnsupported: 'Browser notifications unavailable here.',
    levelLabel: {
      close: 'Close',
      watch: 'Watch',
      info: 'Info',
    },
    noEventsHeading: (radiusKm) => `No tracked events within ${radiusKm.toLocaleString()} km right now`,
    safetyDisclaimer:
      'Informational only — feeds may be delayed or incomplete. Always follow your national weather/disaster authority and local emergency instructions.',
    heuristicNote: 'Levels reflect heuristic distance + severity rules, not official warnings.',
    backToNearMe: '← Back to Near me',
    weatherTitle: 'Weather at My Location (5-Day)',
    weatherPrecisionNote: '0.5° model grid (~50 km precision) · sampled locally from loaded forecast grids',
    weatherLoading: (loaded, total) => `Sampling 5-day frames (${loaded}/${total})…`,
    weatherUnavailable: 'No forecast model grids loaded yet.',
    weatherTemp: 'Temp',
    weatherWind: 'Wind',
    weatherPrecip: 'Precip',
    weatherNow: 'Now',
    cycloneCurrent: 'Current center',
    cycloneApproach: 'Closest approach (120 h)',
    cycloneOfficial: 'Official',
    cycloneLocalWeatherAtApproach: 'Local forecast at approach',
    toastNewAlertTitle: (count) =>
      count === 1 ? 'New nearby hazard alert' : `${count} new nearby hazard alerts`,
    toastDismiss: 'Dismiss',
    toastOpenNearMe: 'Open Near me',
    geoErrDenied: 'Location permission was denied. You can still pick a point on the globe or search a city.',
    geoErrTimeout: 'Location request timed out. Try again, pick on the globe, or search a city.',
    geoErrUnavailable: 'Location is currently unavailable on this device. Try picking on the globe or searching a city.',
    geoErrInsecure: 'Browser geolocation requires HTTPS or localhost. Use Pick on globe or City search instead.',
    geoErrUnsupported: 'Browser geolocation is not supported here. Use Pick on globe or City search instead.',
    compass: COMPASS_EN,
    typeName: TYPE_EN,
    formatAge: formatAgeEn,
    formatSummaryLine: ({ type, magnitude, distanceKm, compass, ageMs }) => {
      const dist = distanceKm < 10 ? `${distanceKm.toFixed(1)} km` : `${Math.round(distanceKm).toLocaleString()} km`;
      const age = formatAgeEn(ageMs);
      if (type === 'earthquake' && typeof magnitude === 'number') {
        return `M${magnitude.toFixed(1)} earthquake, ${dist} ${COMPASS_EN[compass]}, ${age}`;
      }
      const label = TYPE_EN[type];
      const cap = label.charAt(0).toUpperCase() + label.slice(1);
      return `${cap}, ${dist} ${COMPASS_EN[compass]}, ${age}`;
    },
  },

  vi: {
    tabLabel: 'Gần tôi',
    panelTitle: 'Gần tôi',
    privacyNote: 'Quyền riêng tư: vị trí chỉ lưu trên thiết bị này, không bao giờ gửi lên máy chủ.',
    locateMe: 'Định vị tôi',
    locating: 'Đang định vị…',
    pickOnGlobe: 'Chọn trên địa cầu',
    pickingActive: 'Nhấn vào một điểm trên địa cầu…',
    cancelPick: 'Hủy chọn',
    cityPlaceholder: 'Tìm thành phố (vd: Hà Nội, Da Nang, Tokyo)…',
    cityLoading: 'Đang tải danh sách thành phố ngoại tuyến…',
    cityNoMatch: 'Không tìm thấy thành phố phù hợp.',
    cityLoadError: 'Chưa thể tải danh sách thành phố ngoại tuyến.',
    clearLocation: 'Xóa',
    rememberDevice: 'Ghi nhớ vị trí trên thiết bị này',
    forgetLocation: 'Quên vị trí',
    locationNotSet: 'Chưa đặt vị trí',
    locationHint: 'Chọn Định vị tôi, nhấn Chọn trên địa cầu, hoặc tìm thành phố ngoại tuyến để xem thiên tai gần bạn.',
    sourceGps: 'Định vị trình duyệt',
    sourceGlobe: 'Chọn trên địa cầu',
    sourceCity: 'Thành phố ngoại tuyến',
    accuracyLabel: (kmText) => `Độ chính xác ±${kmText}`,
    radiusLabel: 'Bán kính',
    notificationsToggle: 'Thông báo trình duyệt cho mức Theo dõi / Gần',
    notificationsDenied: 'Thông báo trình duyệt đang bị chặn trong cài đặt trang.',
    notificationsUnsupported: 'Trình duyệt này không hỗ trợ thông báo.',
    levelLabel: {
      close: 'Gần',
      watch: 'Theo dõi',
      info: 'Thông tin',
    },
    noEventsHeading: (radiusKm) =>
      `Hiện không có sự kiện nào được ghi nhận trong phạm vi ${radiusKm.toLocaleString()} km`,
    safetyDisclaimer:
      'Chỉ mang tính tham khảo — dữ liệu có thể chậm hoặc chưa đầy đủ. Luôn tuân theo cảnh báo của cơ quan khí tượng/phòng chống thiên tai quốc gia và hướng dẫn khẩn cấp tại địa phương.',
    heuristicNote: 'Mức cảnh báo dựa trên quy tắc khoảng cách + mức độ tham khảo, không phải cảnh báo chính thức.',
    backToNearMe: '← Quay lại Gần tôi',
    weatherTitle: 'Thời tiết tại vị trí của bạn (5 ngày)',
    weatherPrecisionNote: 'Lưới mô hình 0,5° (~50 km) · lấy mẫu cục bộ từ lưới dự báo đã tải',
    weatherLoading: (loaded, total) => `Đang lấy mẫu 5 ngày (${loaded}/${total})…`,
    weatherUnavailable: 'Chưa có lưới mô hình thời tiết nào được tải.',
    weatherTemp: 'Nhiệt độ',
    weatherWind: 'Gió',
    weatherPrecip: 'Mưa',
    weatherNow: 'Hiện tại',
    cycloneCurrent: 'Tâm bão hiện tại',
    cycloneApproach: 'Tiếp cận gần nhất (120 giờ)',
    cycloneOfficial: 'Chính thức',
    cycloneLocalWeatherAtApproach: 'Dự báo tại vị trí bạn lúc gần nhất',
    toastNewAlertTitle: (count) =>
      count === 1 ? 'Cảnh báo thiên tai mới gần bạn' : `${count} cảnh báo thiên tai mới gần bạn`,
    toastDismiss: 'Đóng',
    toastOpenNearMe: 'Mở Gần tôi',
    geoErrDenied: 'Quyền truy cập vị trí đã bị từ chối. Bạn vẫn có thể chọn điểm trên địa cầu hoặc tìm thành phố.',
    geoErrTimeout: 'Hết thời gian chờ định vị. Hãy thử lại, chọn trên địa cầu hoặc tìm thành phố.',
    geoErrUnavailable: 'Thiết bị hiện không xác định được vị trí. Hãy thử chọn trên địa cầu hoặc tìm thành phố.',
    geoErrInsecure: 'Định vị trình duyệt yêu cầu HTTPS hoặc localhost. Hãy dùng Chọn trên địa cầu hoặc Tìm thành phố.',
    geoErrUnsupported: 'Trình duyệt không hỗ trợ định vị. Hãy dùng Chọn trên địa cầu hoặc Tìm thành phố.',
    compass: COMPASS_VI,
    typeName: TYPE_VI,
    formatAge: formatAgeVi,
    formatSummaryLine: ({ type, magnitude, distanceKm, compass, ageMs }) => {
      const dist = distanceKm < 10 ? `${distanceKm.toFixed(1)} km` : `${Math.round(distanceKm).toLocaleString()} km`;
      const age = formatAgeVi(ageMs);
      if (type === 'earthquake' && typeof magnitude === 'number') {
        return `Động đất M${magnitude.toFixed(1)}, cách ${dist} hướng ${COMPASS_VI[compass]}, ${age}`;
      }
      const label = TYPE_VI[type];
      const cap = label.charAt(0).toUpperCase() + label.slice(1);
      return `${cap}, cách ${dist} hướng ${COMPASS_VI[compass]}, ${age}`;
    },
  },
};

export interface TrainingReportStrings {
  sectionTitle: string;
  sectionSubtitle: string;
  gatePassed: (modelName: string) => string;
  gateFailed: string;
  notAvailable: string;
  trainPeriod: string;
  valPeriod: string;
  testPeriod: string;
  gapNote: (days: number) => string;
  datasetStats: string;
  hardwareVram: string;
  varTemp: string;
  varWind: string;
  regions: Record<'box' | 'se_asia' | 'vietnam_land' | 'land' | 'sea', string>;
  colModel: string;
  colRmse: string;
  colMae: string;
  colBias: string;
  colVsGfs: string;
  colVsClim: string;
  colExtremes: string;
  sigNote: string;
  learningCurveTitle: string;
  featureImportanceTitle: string;
  errorMapTitle: string;
  errorMapCaption: string;
  driftHeading: string;
  gfsMlModelTag: string;
  gfsMlLegendNote: string;
  closenessToEra5Badge: string;
  era5ReanalysisCaveat: string;
  era5ConsistencyHeading: string;
  stormGuardHeading: string;
  driftMonitorTitle: string;
  driftMonitorSubtitle: string;
  driftStatusWarn: string;
  driftStatusOk: string;
  driftStatusInsufficient: string;
  driftWindow14d: string;
  driftWindow30d: string;
  driftColMetric: string;
  driftColN: string;
  driftColGfs: string;
  driftColMl: string;
  driftColRatio: string;
  driftColBaseline: string;
  driftGfsUpgradeNote: string;
  driftNeverDisableNote: string;
}

export const TRAINING_I18N: Record<NearLocale, TrainingReportStrings> = {
  en: {
    sectionTitle: 'SE Asia ML Training Report',
    sectionSubtitle: 'Closeness to ERA5 — bias-correcting NOAA GFS 2m temperature & 10m wind over 0–30°N, 90–130°E',
    gatePassed: (m) => `Gate Passed · Production: ${m}`,
    gateFailed: 'No model passed the gate',
    notAvailable: 'Training report not yet generated. Run the /ml training and evaluation pipeline.',
    trainPeriod: 'Train',
    valPeriod: 'Validation',
    testPeriod: 'Untouched Test',
    gapNote: (d) => `${d}-day leakage gap between splits`,
    datasetStats: 'Dataset & Splits',
    hardwareVram: 'Training & GPU VRAM',
    varTemp: '2m Temp (°C)',
    varWind: '10m Wind (m/s)',
    regions: {
      box: 'SE Asia Box (0–30°N, 90–130°E)',
      se_asia: 'SE Asia Core (5–25°N, 100–115°E)',
      vietnam_land: 'Vietnam Land (8–24°N, 102–110°E)',
      land: 'Land points',
      sea: 'Sea points',
    },
    colModel: 'Model',
    colRmse: 'RMSE (vs ERA5)',
    colMae: 'MAE',
    colBias: 'Bias',
    colVsGfs: 'Δ vs GFS (95% CI)',
    colVsClim: 'Δ vs Clim (95% CI)',
    colExtremes: 'Top 5% RMSE',
    sigNote: '★ 95% block-bootstrap CI excludes zero (statistically meaningful). Metrics measure closeness to ERA5; negative Δ = closer to ERA5.',
    learningCurveTitle: 'Validation Learning Curve (Closeness to ERA5)',
    featureImportanceTitle: 'LightGBM Feature Importance (Gain %)',
    errorMapTitle: 'Raw GFS Mean Difference vs ERA5 (GFS − ERA5) on Test Set',
    errorMapCaption: 'Blue = GFS lower than ERA5 · Red = GFS higher than ERA5 · 0–30°N, 90–130°E',
    driftHeading: 'GFS Operational Version & Data Consistency Notes',
    gfsMlModelTag: 'Physics + ML correction',
    gfsMlLegendNote: 'GFS-ML (SE Asia): only 2m Temperature & 10m Wind (with 14–20 m/s storm guard) are ML-corrected inside 0–30°N, 90–130°E (5° edge blend); Clouds, Precip & Pressure are unmodified GFS.',
    closenessToEra5Badge: 'Closeness to ERA5 (Reanalysis)',
    era5ReanalysisCaveat: 'Important: ERA5 is a gridded atmospheric reanalysis, not station observations. Scores below measure closeness to ERA5; ERA5 also smooths tropical cyclone peak winds relative to higher-resolution NWP and observations.',
    era5ConsistencyHeading: 'ERA5 Data Consistency & ERA5T',
    stormGuardHeading: 'Wind Storm Guard (14 → 20 m/s)',
    driftMonitorTitle: 'Rolling Drift Monitor (GFS-ML vs Raw GFS)',
    driftMonitorSubtitle: 'Closeness to ERA5 · SE Asia (5–25°N, 100–115°E) · Leads +24h & +72h',
    driftStatusWarn: 'Drift Warning',
    driftStatusOk: 'Within Margin',
    driftStatusInsufficient: 'Low Sample',
    driftWindow14d: '14-Day Rolling',
    driftWindow30d: '30-Day Rolling',
    driftColMetric: 'Var · Lead',
    driftColN: 'n',
    driftColGfs: 'GFS',
    driftColMl: 'GFS-ML',
    driftColRatio: 'Ratio',
    driftColBaseline: 'Test Ref',
    driftGfsUpgradeNote: 'Trained on GFS v16-era data; accuracy may change after a GFS upgrade.',
    driftNeverDisableNote: 'Monitoring only — GFS-ML is never disabled automatically.',
  },
  vi: {
    sectionTitle: 'Báo cáo Huấn luyện ML Đông Nam Á',
    sectionSubtitle: 'Độ sát với ERA5 — hiệu chỉnh nhiệt độ 2m & gió 10m của NOAA GFS trong vùng 0–30°B, 90–130°Đ',
    gatePassed: (m) => `Đạt chuẩn · Triển khai: ${m}`,
    gateFailed: 'Chưa mô hình nào vượt ngưỡng đánh giá',
    notAvailable: 'Chưa có báo cáo huấn luyện ML. Hãy chạy quy trình huấn luyện và đánh giá /ml.',
    trainPeriod: 'Huấn luyện',
    valPeriod: 'Kiểm định',
    testPeriod: 'Kiểm tra độc lập',
    gapNote: (d) => `Cách ly ${d} ngày giữa các tập để tránh rò rỉ dữ liệu`,
    datasetStats: 'Tập dữ liệu & Phân chia',
    hardwareVram: 'Thời gian & VRAM GPU',
    varTemp: 'Nhiệt độ 2m (°C)',
    varWind: 'Gió 10m (m/s)',
    regions: {
      box: 'Vùng Đông Nam Á (0–30°B, 90–130°Đ)',
      se_asia: 'Lõi ĐNA (5–25°B, 100–115°Đ)',
      vietnam_land: 'Đất liền Việt Nam (8–24°B, 102–110°Đ)',
      land: 'Điểm đất liền',
      sea: 'Điểm trên biển',
    },
    colModel: 'Mô hình',
    colRmse: 'RMSE (vs ERA5)',
    colMae: 'MAE',
    colBias: 'Độ lệch',
    colVsGfs: 'Δ so với GFS (CI 95%)',
    colVsClim: 'Δ so với Clim (CI 95%)',
    colExtremes: 'Top 5% cực đoan',
    sigNote: '★ Khoảng tin cậy 95% (block bootstrap) không chứa 0. Các chỉ số đo độ sát với ERA5; Δ âm = sát ERA5 hơn.',
    learningCurveTitle: 'Đường cong học (Độ sát với ERA5)',
    featureImportanceTitle: 'Độ quan trọng đặc trưng LightGBM (% Gain)',
    errorMapTitle: 'Sai lệch trung bình GFS thô so với ERA5 (GFS − ERA5)',
    errorMapCaption: 'Xanh = GFS thấp hơn ERA5 · Đỏ = GFS cao hơn ERA5 · 0–30°B, 90–130°Đ',
    driftHeading: 'Ghi chú phiên bản GFS & tính nhất quán dữ liệu',
    gfsMlModelTag: 'Vật lý + Hiệu chỉnh ML',
    gfsMlLegendNote: 'GFS-ML (Đông Nam Á): chỉ hiệu chỉnh Nhiệt độ 2m & Gió 10m (kèm bảo vệ bão 14–20 m/s) trong vùng 0–30°B, 90–130°Đ (chuyển tiếp mượt 5°); Mây, Mưa & Áp suất giữ nguyên từ GFS.',
    closenessToEra5Badge: 'Độ sát với ERA5 (Tái phân tích)',
    era5ReanalysisCaveat: 'Lưu ý: ERA5 là dữ liệu tái phân tích dạng lưới, không phải quan trắc trạm đo. Các chỉ số đo độ sát với ERA5; ERA5 cũng làm mượt tốc độ gió đỉnh bão so với mô hình phân giải cao và quan trắc.',
    era5ConsistencyHeading: 'Tính nhất quán ERA5 & ERA5T',
    stormGuardHeading: 'Bảo vệ gió bão (14 → 20 m/s)',
    driftMonitorTitle: 'Giám sát trôi mô hình (GFS-ML vs GFS thô)',
    driftMonitorSubtitle: 'Độ sát với ERA5 · Đông Nam Á (5–25°B, 100–115°Đ) · Hạn +24h & +72h',
    driftStatusWarn: 'Cảnh báo trôi',
    driftStatusOk: 'Trong ngưỡng',
    driftStatusInsufficient: 'Ít mẫu',
    driftWindow14d: '14 ngày gần nhất',
    driftWindow30d: '30 ngày gần nhất',
    driftColMetric: 'Biến · Hạn',
    driftColN: 'n',
    driftColGfs: 'GFS',
    driftColMl: 'GFS-ML',
    driftColRatio: 'Tỷ lệ',
    driftColBaseline: 'Chuẩn test',
    driftGfsUpgradeNote: 'Huấn luyện trên dữ liệu giai đoạn GFS v16; độ chính xác có thể thay đổi sau khi GFS nâng cấp.',
    driftNeverDisableNote: 'Chỉ giám sát cảnh báo — không bao giờ tự động tắt GFS-ML.',
  },
};
