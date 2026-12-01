/**
 * High-Performance Chart.js Visualizer
 * Dual Theme Support (Light/Dark) + Linear Fuzzy Coordinate Marker
 */

let radarChartInstance = null;
let fuzzyChartInstance = null;

function getThemeColors() {
  const isDark = document.documentElement.getAttribute('data-theme') !== 'light';
  return {
    gridColor: isDark ? 'rgba(255, 255, 255, 0.08)' : 'rgba(15, 23, 42, 0.08)',
    labelColor: isDark ? '#cbd5e1' : '#334155',
    tickColor: isDark ? '#64748b' : '#94a3b8',
    pointLabelColor: isDark ? '#f8fafc' : '#0f172a'
  };
}

function interpolateMembership(xArr, yArr, targetX) {
  if (!xArr || !yArr || xArr.length === 0) return 0;
  if (targetX <= xArr[0]) return yArr[0];
  if (targetX >= xArr[xArr.length - 1]) return yArr[yArr.length - 1];

  for (let i = 0; i < xArr.length - 1; i++) {
    const x0 = xArr[i];
    const x1 = xArr[i + 1];
    if (targetX >= x0 && targetX <= x1) {
      const span = x1 - x0;
      if (span === 0) return yArr[i];
      const t = (targetX - x0) / span;
      return yArr[i] + t * (yArr[i + 1] - yArr[i]);
    }
  }
  return 0;
}

export function initRadarChart(canvasId) {
  const canvas = document.getElementById(canvasId);
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  const theme = getThemeColors();

  if (radarChartInstance) {
    radarChartInstance.destroy();
  }

  radarChartInstance = new Chart(ctx, {
    type: 'radar',
    data: {
      labels: ['Depression', 'Anxiety', 'Stress'],
      datasets: [
        {
          label: 'ANN Estimated DASS-42 (0-42)',
          data: [0, 0, 0],
          backgroundColor: 'rgba(99, 102, 241, 0.28)',
          borderColor: '#6366f1',
          borderWidth: 2.5,
          pointBackgroundColor: '#ffffff',
          pointBorderColor: '#4f46e5',
          pointBorderWidth: 2,
          pointRadius: 4,
          pointHoverRadius: 7
        },
        {
          label: 'Moderate Clinical Threshold',
          data: [14, 10, 19],
          borderColor: 'rgba(245, 158, 11, 0.7)',
          borderDash: [5, 5],
          borderWidth: 1.8,
          pointRadius: 0,
          fill: false
        }
      ]
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      scales: {
        r: {
          min: 0,
          max: 42,
          ticks: {
            stepSize: 7,
            color: theme.tickColor,
            backdropColor: 'transparent',
            font: { size: 10, weight: '500' }
          },
          grid: { color: theme.gridColor },
          angleLines: { color: theme.gridColor },
          pointLabels: {
            color: theme.pointLabelColor,
            font: { size: 11, weight: '700' }
          }
        }
      },
      plugins: {
        legend: {
          position: 'bottom',
          labels: {
            color: theme.labelColor,
            font: { size: 11, weight: '600' },
            boxWidth: 14,
            padding: 12
          }
        },
        tooltip: {
          backgroundColor: 'rgba(15, 23, 42, 0.92)',
          titleFont: { weight: '700' },
          padding: 10,
          cornerRadius: 8
        }
      }
    }
  });
}

export function updateRadarChart(depScore, anxScore, strScore) {
  if (!radarChartInstance) return;
  radarChartInstance.data.datasets[0].data = [depScore, anxScore, strScore];
  radarChartInstance.update();
}

export function initFuzzyCurvesChart(canvasId, visualsData, currentSubscale = 'depression', currentPatientScore = 0) {
  const canvas = document.getElementById(canvasId);
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  const theme = getThemeColors();

  const xLabels = visualsData.dass_x;
  const subscaleData = visualsData[currentSubscale];

  const colors = {
    Normal: '#10b981',
    Mild: '#06b6d4',
    Moderate: '#f59e0b',
    Severe: '#f97316',
    Extremely_Severe: '#ef4444'
  };

  const datasets = Object.keys(subscaleData).map(term => ({
    label: term.replace('_', ' '),
    data: xLabels.map((x, idx) => ({ x: x, y: subscaleData[term][idx] })),
    borderColor: colors[term] || '#818cf8',
    backgroundColor: 'transparent',
    borderWidth: 2.2,
    pointRadius: 0,
    tension: 0
  }));

  // Draw crisp vertical score marker and exact membership intersections μ(x)
  if (currentPatientScore !== undefined && currentPatientScore !== null) {
    const clampedScore = Math.max(0, Math.min(42, Number(currentPatientScore)));

    datasets.push({
      label: `Patient Score: ${clampedScore.toFixed(1)} pt`,
      data: [
        { x: clampedScore, y: 0 },
        { x: clampedScore, y: 1.0 }
      ],
      borderColor: '#ec4899',
      backgroundColor: '#ec4899',
      borderDash: [5, 4],
      borderWidth: 2.2,
      pointRadius: [0, 5],
      pointBackgroundColor: '#ec4899',
      showLine: true
    });

    const activeDots = [];
    Object.keys(subscaleData).forEach(term => {
      const muVal = interpolateMembership(xLabels, subscaleData[term], clampedScore);
      if (muVal > 0.01) {
        activeDots.push({ x: clampedScore, y: Number(muVal.toFixed(3)), term: term.replace('_', ' ') });
      }
    });

    if (activeDots.length > 0) {
      datasets.push({
        label: 'Active Degrees μ(x)',
        data: activeDots,
        borderColor: '#ffffff',
        backgroundColor: '#ec4899',
        borderWidth: 2,
        pointRadius: 6,
        pointHoverRadius: 8,
        showLine: false
      });
    }
  }

  if (fuzzyChartInstance) {
    fuzzyChartInstance.destroy();
  }

  fuzzyChartInstance = new Chart(ctx, {
    type: 'line',
    data: { datasets },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      scales: {
        x: {
          type: 'linear',
          min: 0,
          max: 42,
          title: {
            display: true,
            text: `${currentSubscale.toUpperCase()} Score Scale (0 to 42 points)`,
            color: theme.labelColor,
            font: { weight: '700', size: 11 }
          },
          ticks: { color: theme.tickColor, stepSize: 3 },
          grid: { color: theme.gridColor }
        },
        y: {
          min: 0,
          max: 1.05,
          title: {
            display: true,
            text: window.innerWidth < 640 ? 'μ(x)' : 'Membership μ(x) [0 - 1]',
            color: theme.labelColor,
            font: { weight: '700', size: 11 }
          },
          ticks: { color: theme.tickColor, stepSize: 0.2 },
          grid: { color: theme.gridColor }
        }
      },
      plugins: {
        legend: {
          position: 'top',
          labels: {
            color: theme.labelColor,
            font: { size: 11, weight: '600' },
            boxWidth: 16,
            padding: 10
          }
        },
        tooltip: {
          backgroundColor: 'rgba(15, 23, 42, 0.92)',
          padding: 10,
          cornerRadius: 8,
          callbacks: {
            label: (context) => {
              const raw = context.raw;
              if (raw && raw.term) {
                return `${raw.term}: μ(${raw.x.toFixed(1)}) = ${raw.y.toFixed(3)}`;
              }
              return `${context.dataset.label}: ${Number(context.parsed.y).toFixed(3)}`;
            }
          }
        }
      }
    }
  });
}

export function refreshChartsTheme() {
  if (radarChartInstance) {
    const theme = getThemeColors();
    radarChartInstance.options.scales.r.grid.color = theme.gridColor;
    radarChartInstance.options.scales.r.angleLines.color = theme.gridColor;
    radarChartInstance.options.scales.r.ticks.color = theme.tickColor;
    radarChartInstance.options.scales.r.pointLabels.color = theme.pointLabelColor;
    radarChartInstance.options.plugins.legend.labels.color = theme.labelColor;
    radarChartInstance.update();
  }
}
