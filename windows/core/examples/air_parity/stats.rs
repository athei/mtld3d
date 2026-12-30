//! Medians, percentiles and how they are printed.

/// `a` over `b` for counts.
pub fn ratio(a: usize, b: usize) -> f64 {
    count(a) / count(b)
}

/// A count as a float; everything counted here is below 2^32.
pub fn count(value: usize) -> f64 {
    f64::from(u32::try_from(value).expect("a count below 2^32"))
}

/// The value `share` of the way through `values` in order, zero without any.
pub fn percentile(values: &[f64], share: f64) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_unstable_by(f64::total_cmp);
    let Some(last) = sorted.len().checked_sub(1) else {
        return 0.0;
    };
    let at = share * count(last);
    let below = (0..last).rev().find(|&index| count(index) <= at);
    let below = below.unwrap_or(0);
    let above = (below + 1).min(last);
    (at - count(below)).mul_add(sorted[above] - sorted[below], sorted[below])
}

pub fn median(values: &[f64]) -> f64 {
    percentile(values, 0.5)
}

/// The mean of the middle half of `values`.
///
/// It is as deaf to interruptions as the median and not bound to the steps of
/// the clock.
pub fn middle_mean(values: &mut [f64]) -> f64 {
    values.sort_unstable_by(f64::total_cmp);
    let quarter = values.len() / 4;
    let middle = &values[quarter..values.len() - quarter];
    middle.iter().sum::<f64>() / count(middle.len())
}

/// The numbers below `len`, a prime, in the order for a round.
///
/// Over `len * (len - 1)` rounds every number comes at every place and right
/// after every other one equally often.
pub fn order(round: usize, len: usize) -> impl Iterator<Item = usize> {
    let stride = 1 + round / len % (len - 1);
    (0..len).map(move |step| (round + step * stride) % len)
}

/// Total, median and 90th percentile over shaders.
pub struct Summary {
    pub total: f64,
    pub median: f64,
    pub p90: f64,
}

impl Summary {
    pub fn new(values: &[f64]) -> Self {
        Self {
            total: values.iter().sum(),
            median: median(values),
            p90: percentile(values, 0.9),
        }
    }
}
