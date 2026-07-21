from prometheus_client import Counter, Histogram, Gauge, REGISTRY

def get_or_create_counter(name, description, *args):
    try:
        return Counter(name, description, *args)
    except ValueError:
        return REGISTRY._names_to_collectors.get(name)

def get_or_create_histogram(name, description, *args, **kwargs):
    try:
        return Histogram(name, description, *args, **kwargs)
    except ValueError:
        return REGISTRY._names_to_collectors.get(name)

def get_or_create_gauge(name, description):
    try:
        return Gauge(name, description)
    except ValueError:
        return REGISTRY._names_to_collectors.get(name)

TOTAL_ANALYSES = get_or_create_counter(
    'vibecheck_analyses_total', 'Total resume analyses'
)
FAILED_ANALYSES = get_or_create_counter(
    'vibecheck_analyses_failed_total', 'Failed analyses'
)
ANALYSIS_LATENCY = get_or_create_histogram(
    'vibecheck_analysis_latency_seconds', 'Analysis latency'
)
ACTIVE_ANALYSES = get_or_create_gauge(
    'vibecheck_active_analyses', 'Currently running analyses'
)
SCORE_HISTOGRAM = get_or_create_histogram(
    'vibecheck_profile_scores',
    'Distribution of profile scores',
    buckets=[10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
)
