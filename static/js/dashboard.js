/* Interactive client-side logic for Smart Canteen Food Waste Management System */

document.addEventListener("DOMContentLoaded", function () {
    // 1. Mobile sidebar toggle
    const sidebar = document.getElementById("appSidebar");
    const backdrop = document.getElementById("sidebarBackdrop");
    const toggleBtn = document.getElementById("sidebarToggleBtn");

    function closeSidebar() {
        if (sidebar) sidebar.classList.remove("open");
        if (backdrop) backdrop.classList.remove("show");
    }

    if (toggleBtn && sidebar && backdrop) {
        toggleBtn.addEventListener("click", function () {
            sidebar.classList.toggle("open");
            backdrop.classList.toggle("show");
        });
        backdrop.addEventListener("click", closeSidebar);
    }

    // 2. Dashboard Charts (when chartData JSON is present)
    const chartDataEl = document.getElementById("dashboardChartData");
    if (chartDataEl && typeof Chart !== "undefined") {
        const chartData = JSON.parse(chartDataEl.textContent);
        initDashboardCharts(chartData);
    }

    // 3. Prediction Feature Importance Chart
    const featureDataEl = document.getElementById("featureImportanceData");
    if (featureDataEl && typeof Chart !== "undefined") {
        const features = JSON.parse(featureDataEl.textContent);
        initFeatureImportanceChart(features);
    }

    // 4. Add/Edit Record live leftover & day-of-week calculation
    initRecordFormHelpers();

    // 5. Prediction form helpers (day-of-week sync, meal defaults fetch, safety margin slider)
    initPredictionFormHelpers();
});

function initDashboardCharts(chartData) {
    const trendCanvas = document.getElementById("wasteTrendChart");
    const mealCanvas = document.getElementById("mealWasteChart");
    const weekdayCanvas = document.getElementById("weekdayWasteChart");

    let trendChart = null;

    function renderTrend(periodKey) {
        if (!trendCanvas) return;
        const series = chartData[periodKey] || chartData.daily;

        if (trendChart) {
            trendChart.destroy();
        }

        trendChart = new Chart(trendCanvas, {
            type: "bar",
            data: {
                labels: series.labels,
                datasets: [
                    {
                        label: "Food Prepared (kg)",
                        data: series.prepared,
                        backgroundColor: "rgba(22, 163, 74, 0.22)",
                        borderColor: "rgba(22, 163, 74, 0.9)",
                        borderWidth: 1.5,
                        borderRadius: 4,
                        order: 2,
                    },
                    {
                        label: "Food Served (kg)",
                        data: series.served,
                        backgroundColor: "rgba(16, 185, 129, 0.65)",
                        borderColor: "rgba(5, 150, 105, 1)",
                        borderWidth: 1,
                        borderRadius: 4,
                        order: 2,
                    },
                    {
                        label: "Food Wasted (kg)",
                        data: series.wasted,
                        type: "line",
                        borderColor: "#dc2626",
                        backgroundColor: "rgba(220, 38, 38, 0.12)",
                        borderWidth: 2.5,
                        tension: 0.25,
                        pointRadius: 3,
                        fill: true,
                        order: 1,
                    },
                ],
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                interaction: { mode: "index", intersect: false },
                plugins: {
                    legend: { position: "top" },
                    tooltip: {
                        callbacks: {
                            afterBody: function (items) {
                                if (!items.length) return "";
                                const idx = items[0].dataIndex;
                                const pct = series.waste_pct[idx];
                                return pct !== undefined ? `Waste Rate: ${pct}%` : "";
                            },
                        },
                    },
                },
                scales: {
                    y: {
                        beginAtZero: true,
                        title: { display: true, text: "Quantity (kg)" },
                    },
                },
            },
        });
    }

    renderTrend("daily");

    document.querySelectorAll("[data-trend-period]").forEach((btn) => {
        btn.addEventListener("click", function () {
            document.querySelectorAll("[data-trend-period]").forEach((b) => {
                b.classList.remove("btn-success");
                b.classList.add("btn-outline-success");
            });
            this.classList.remove("btn-outline-success");
            this.classList.add("btn-success");
            renderTrend(this.getAttribute("data-trend-period"));
        });
    });

    if (mealCanvas) {
        new Chart(mealCanvas, {
            type: "doughnut",
            data: {
                labels: chartData.by_meal.labels,
                datasets: [
                    {
                        label: "Food Wasted (kg)",
                        data: chartData.by_meal.wasted,
                        backgroundColor: ["#22c55e", "#f59e0b", "#ef4444"],
                        borderWidth: 2,
                        borderColor: "#ffffff",
                    },
                ],
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: { position: "bottom" },
                    tooltip: {
                        callbacks: {
                            label: function (ctx) {
                                const val = ctx.parsed;
                                const pct = chartData.by_meal.waste_pct[ctx.dataIndex];
                                return `${ctx.label}: ${val} kg wasted (${pct}% waste rate)`;
                            },
                        },
                    },
                },
            },
        });
    }

    if (weekdayCanvas) {
        new Chart(weekdayCanvas, {
            type: "bar",
            data: {
                labels: chartData.by_weekday.labels.map((d) => d.slice(0, 3)),
                datasets: [
                    {
                        label: "Avg Served (kg)",
                        data: chartData.by_weekday.avg_served,
                        backgroundColor: "rgba(21, 128, 61, 0.75)",
                        borderRadius: 4,
                    },
                    {
                        label: "Avg Wasted (kg)",
                        data: chartData.by_weekday.avg_wasted,
                        backgroundColor: "rgba(239, 68, 68, 0.75)",
                        borderRadius: 4,
                    },
                ],
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: { legend: { position: "top" } },
                scales: {
                    y: {
                        beginAtZero: true,
                        title: { display: true, text: "Avg kg per Meal" },
                    },
                },
            },
        });
    }
}

function initFeatureImportanceChart(features) {
    const canvas = document.getElementById("featureImportanceChart");
    if (!canvas || !features.length) return;

    new Chart(canvas, {
        type: "bar",
        data: {
            labels: features.map((f) => f.feature),
            datasets: [
                {
                    label: "Relative Importance (%)",
                    data: features.map((f) => f.importance_pct),
                    backgroundColor: "rgba(21, 128, 61, 0.8)",
                    borderRadius: 4,
                },
            ],
        },
        options: {
            indexAxis: "y",
            responsive: true,
            maintainAspectRatio: false,
            plugins: { legend: { display: false } },
            scales: {
                x: {
                    beginAtZero: true,
                    max: 100,
                    title: { display: true, text: "Importance (%)" },
                },
            },
        },
    });
}

function getDayNameFromISODate(dateStr) {
    if (!dateStr) return "";
    const parts = dateStr.split("-");
    if (parts.length !== 3) return "";
    const dt = new Date(Number(parts[0]), Number(parts[1]) - 1, Number(parts[2]));
    const days = ["Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"];
    return Number.isNaN(dt.getTime()) ? "" : days[dt.getDay()];
}

function initRecordFormHelpers() {
    const dateInput = document.getElementById("recordDateInput");
    const dayDisplay = document.getElementById("recordDayDisplay");
    const prepInput = document.getElementById("foodPreparedInput");
    const servedInput = document.getElementById("foodServedInput");
    const wastedDisplay = document.getElementById("foodWastedDisplay");
    const wastePctBadge = document.getElementById("liveWastePctBadge");
    const validationHint = document.getElementById("servedValidationHint");
    const submitBtn = document.getElementById("recordSubmitBtn");

    if (!prepInput || !servedInput || !wastedDisplay) return;

    function syncDay() {
        if (dateInput && dayDisplay) {
            dayDisplay.value = getDayNameFromISODate(dateInput.value) || "";
        }
    }

    function syncWaste() {
        const prep = parseFloat(prepInput.value);
        const served = parseFloat(servedInput.value);

        if (Number.isNaN(prep) || Number.isNaN(served)) {
            wastedDisplay.value = "";
            if (wastePctBadge) wastePctBadge.textContent = "Waste: --%";
            return;
        }

        if (prep < 0 || served < 0) {
            wastedDisplay.value = "Invalid";
            if (validationHint) {
                validationHint.textContent = "Quantities cannot be negative.";
                validationHint.classList.remove("d-none");
            }
            if (submitBtn) submitBtn.disabled = true;
            return;
        }

        if (served > prep) {
            wastedDisplay.value = "Invalid";
            if (validationHint) {
                validationHint.textContent = "Food served cannot exceed food prepared.";
                validationHint.classList.remove("d-none");
            }
            if (submitBtn) submitBtn.disabled = true;
            return;
        }

        if (validationHint) validationHint.classList.add("d-none");
        if (submitBtn) submitBtn.disabled = false;

        const wasted = Math.max(0, prep - served);
        wastedDisplay.value = wasted.toFixed(2);
        const pct = prep > 0 ? (wasted / prep) * 100 : 0;
        if (wastePctBadge) {
            wastePctBadge.textContent = `Waste: ${pct.toFixed(1)}%`;
        }
    }

    if (dateInput) dateInput.addEventListener("change", syncDay);
    prepInput.addEventListener("input", syncWaste);
    servedInput.addEventListener("input", syncWaste);

    syncDay();
    syncWaste();
}

function initPredictionFormHelpers() {
    const targetDateInput = document.getElementById("predTargetDate");
    const daySelect = document.getElementById("predDaySelect");
    const mealSelect = document.getElementById("predMealSelect");
    const studentsInput = document.getElementById("predStudentsInput");
    const prevConsInput = document.getElementById("predPrevConsInput");
    const prevWasteInput = document.getElementById("predPrevWasteInput");
    const marginRange = document.getElementById("safetyMarginRange");
    const marginInput = document.getElementById("safetyMarginInput");

    if (targetDateInput && daySelect) {
        targetDateInput.addEventListener("change", function () {
            const dayName = getDayNameFromISODate(this.value);
            if (dayName) {
                daySelect.value = dayName;
            }
        });
    }

    if (marginRange && marginInput) {
        marginRange.addEventListener("input", function () {
            marginInput.value = this.value;
        });
        marginInput.addEventListener("input", function () {
            const val = Math.min(15, Math.max(0, parseFloat(this.value) || 0));
            marginRange.value = val;
        });
    }

    const loadDefaultsBtn = document.getElementById("loadMealDefaultsBtn");
    if (loadDefaultsBtn && mealSelect) {
        loadDefaultsBtn.addEventListener("click", async function () {
            const meal = encodeURIComponent(mealSelect.value);
            try {
                const resp = await fetch(`/api/meal-defaults?meal_type=${meal}`);
                if (!resp.ok) return;
                const data = await resp.json();
                if (studentsInput) studentsInput.value = data.num_students;
                if (prevConsInput) prevConsInput.value = data.prev_food_consumption_kg;
                if (prevWasteInput) prevWasteInput.value = data.prev_food_waste_kg;
            } catch (err) {
                console.error("Failed to fetch meal defaults:", err);
            }
        });
    }
}
