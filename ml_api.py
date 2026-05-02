"""
Travlio ML Recommendation API
Run: python ml_api.py
Requires: pip install flask requests numpy
"""

from flask import Flask, request, jsonify
import requests
import numpy as np

app = Flask(__name__)

# ── CONFIG ────────────────────────────────────────────────────
WP_HOTELS_URL = 'http://localhost/wp-json/travlio-ml/v1/hotels'  # change to your WP URL

# ── Fetch hotels from WordPress ───────────────────────────────
def fetch_hotels():
    try:
        res = requests.get(WP_HOTELS_URL, timeout=10)
        data = res.json()
        return data.get('data', [])
    except Exception as e:
        print(f"Error fetching hotels: {e}")
        return []

# ── Scoring engine ────────────────────────────────────────────
def score_hotel(hotel, prefs):
    score = 0
    reasons = []

    budget      = prefs.get('budget', 100)
    style       = prefs.get('style', '').lower()
    facility    = prefs.get('facility', '').lower()
    min_rating  = prefs.get('rating', 0)
    group       = prefs.get('group', 'couple')
    duration    = prefs.get('duration', 3)

    min_price   = hotel.get('min_price', 0)
    max_price   = hotel.get('max_price', 9999)
    rating      = hotel.get('rating', 0)
    themes      = [t.lower() for t in hotel.get('themes', [])]
    facilities  = [f.lower() for f in hotel.get('facilities', [])]
    room_count  = hotel.get('room_count', 0)

    # ── 1. Budget match (30 points) ───────────────────────────
    if min_price == 0:
        score += 10  # unknown price, neutral
    elif min_price <= budget:
        # How well does it fit? Closer to budget ceiling = better value
        budget_fit = 1 - ((budget - min_price) / max(budget, 1)) * 0.5
        pts = int(30 * budget_fit)
        score += pts
        reasons.append('fits budget')
    else:
        # Over budget — penalize proportionally
        over = (min_price - budget) / max(budget, 1)
        score -= int(20 * min(over, 1))

    # ── 2. Travel style match (25 points) ─────────────────────
    if style:
        for theme in themes:
            if style in theme or theme in style:
                score += 25
                reasons.append(f'{theme} style')
                break
        else:
            score += 0
    else:
        score += 12  # no preference, neutral

    # ── 3. Facility match (20 points) ────────────────────────
    if facility:
        for fac in facilities:
            if facility in fac or fac in facility:
                score += 20
                reasons.append(facility)
                break
    else:
        score += 10  # no preference, neutral

    # ── 4. Rating match (15 points) ──────────────────────────
    if rating >= min_rating:
        if rating >= 4.5:
            score += 15
        elif rating >= 4.0:
            score += 12
        elif rating >= 3.0:
            score += 8
        else:
            score += 4
    else:
        score -= 10  # below required rating

    # ── 5. Group size fit (10 points) ────────────────────────
    if group == 'family' and room_count >= 2:
        score += 10
        reasons.append('family-friendly')
    elif group == 'group' and room_count >= 3:
        score += 10
        reasons.append('group-ready')
    elif group in ['solo', 'couple']:
        score += 8  # most hotels suit solo/couple

    # ── 6. Bonus: total cost fits duration ────────────────────
    if min_price > 0:
        total_cost = min_price * duration
        if total_cost <= budget * duration * 1.1:
            score += 5
            reasons.append('great total value')

    return max(0, score), reasons

# ── Normalize scores to 0–100 ─────────────────────────────────
def normalize_scores(scored_hotels):
    if not scored_hotels:
        return []
    scores = [s['raw_score'] for s in scored_hotels]
    max_s  = max(scores) if max(scores) > 0 else 1
    min_s  = min(scores)
    for h in scored_hotels:
        normalized = ((h['raw_score'] - min_s) / (max_s - min_s)) * 100
        h['match_score'] = max(1, round(normalized))
    return scored_hotels

# ── Main recommendation endpoint ──────────────────────────────
@app.route('/recommend', methods=['POST'])
def recommend():
    prefs = request.get_json()
    if not prefs:
        return jsonify({'error': 'No preferences provided'}), 400

    hotels = fetch_hotels()
    if not hotels:
        return jsonify({'error': 'Could not load hotel data from WordPress'}), 502

    scored = []
    for hotel in hotels:
        raw_score, reasons = score_hotel(hotel, prefs)
        scored.append({
            'id':          hotel['id'],
            'name':        hotel['name'],
            'url':         hotel['url'],
            'thumbnail':   hotel['thumbnail'],
            'location':    hotel['location'],
            'min_price':   hotel['min_price'],
            'max_price':   hotel['max_price'],
            'rating':      hotel['rating'],
            'stars':       hotel['stars'],
            'themes':      hotel['themes'],
            'facilities':  hotel['facilities'],
            'raw_score':   raw_score,
            'reasons':     reasons,
        })

    # Sort by score descending
    scored.sort(key=lambda x: x['raw_score'], reverse=True)

    # Normalize and return top 9
    top = normalize_scores(scored[:9])

    # Remove raw_score from response
    for h in top:
        h.pop('raw_score', None)

    return jsonify({'recommendations': top, 'total_hotels': len(hotels)})

# ── Health check ──────────────────────────────────────────────
@app.route('/health', methods=['GET'])
def health():
    return jsonify({'status': 'ok', 'service': 'Travlio ML API'})

if __name__ == '__main__':
    print("🚀 Travlio ML API running on http://localhost:5000")
    app.run(host='0.0.0.0', port=5000, debug=True)