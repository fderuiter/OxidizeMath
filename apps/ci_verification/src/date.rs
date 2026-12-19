use crate::CiVerificationError;
use std::fmt;
use std::time::{SystemTime, UNIX_EPOCH};

/// Calendar date in UTC (`YYYY-MM-DD`) parsed without external crate dependencies.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SimpleDate {
    /// Four-digit Gregorian year (e.g., `2026`).
    pub year: u16,
    /// Calendar month (`1..=12`).
    pub month: u8,
    /// Day of month (`1..=31`, bounded per month and leap year).
    pub day: u8,
}

impl SimpleDate {
    /// Constructs a validated Gregorian calendar date.
    pub fn new(year: u16, month: u8, day: u8) -> Result<Self, CiVerificationError> {
        if !(1..=12).contains(&month) {
            return Err(CiVerificationError::InvalidDate(format!(
                "month `{month}` out of range 1..=12"
            )));
        }
        let max_day = days_in_month(year, month);
        if day == 0 || day > max_day {
            return Err(CiVerificationError::InvalidDate(format!(
                "day `{day}` out of range 1..={max_day} for {year:04}-{month:02}"
            )));
        }
        Ok(Self { year, month, day })
    }
}

impl fmt::Display for SimpleDate {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:04}-{:02}-{:02}", self.year, self.month, self.day)
    }
}

const fn is_leap_year(year: u16) -> bool {
    (year.is_multiple_of(4) && !year.is_multiple_of(100)) || year.is_multiple_of(400)
}

const fn days_in_month(year: u16, month: u8) -> u8 {
    match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 if is_leap_year(year) => 29,
        2 => 28,
        _ => 0,
    }
}

/// Parses a strict `YYYY-MM-DD` calendar date string.
pub fn parse_iso_date(raw: &str) -> Result<SimpleDate, CiVerificationError> {
    let s = raw.trim();
    let bytes = s.as_bytes();
    if bytes.len() != 10 || bytes[4] != b'-' || bytes[7] != b'-' {
        return Err(CiVerificationError::InvalidDate(format!(
            "expected `YYYY-MM-DD` date, got `{raw}`"
        )));
    }
    let year: u16 = s[0..4]
        .parse()
        .map_err(|_| CiVerificationError::InvalidDate(format!("invalid year in date `{raw}`")))?;
    let month: u8 = s[5..7]
        .parse()
        .map_err(|_| CiVerificationError::InvalidDate(format!("invalid month in date `{raw}`")))?;
    let day: u8 = s[8..10]
        .parse()
        .map_err(|_| CiVerificationError::InvalidDate(format!("invalid day in date `{raw}`")))?;
    SimpleDate::new(year, month, day)
}

/// Converts days since Unix epoch (`1970-01-01`) to a proleptic Gregorian UTC date.
///
/// Uses Howard Hinnant's civil-from-days integer algorithm.
#[must_use]
pub fn utc_date_from_unix_days(days_since_epoch: i64) -> SimpleDate {
    let z = days_since_epoch + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = (y + i64::from(m <= 2)) as u16;
    SimpleDate {
        year,
        month: m as u8,
        day: d as u8,
    }
}

/// Returns the current system UTC calendar date.
#[must_use]
pub fn current_utc_date() -> SimpleDate {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    utc_date_from_unix_days((secs / 86_400) as i64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_iso_date_valid_and_invalid() {
        assert_eq!(
            parse_iso_date("2026-12-18").unwrap(),
            SimpleDate {
                year: 2026,
                month: 12,
                day: 18
            }
        );
        assert_eq!(
            parse_iso_date("2024-02-29").unwrap().to_string(),
            "2024-02-29"
        );
        assert!(parse_iso_date("2025-02-29").is_err());
        assert!(parse_iso_date("2026-13-01").is_err());
        assert!(parse_iso_date("2026-00-10").is_err());
        assert!(parse_iso_date("2026-1-01").is_err());
        assert!(parse_iso_date("not-a-date").is_err());
    }

    #[test]
    fn test_utc_date_from_unix_days_known_dates() {
        assert_eq!(
            utc_date_from_unix_days(0),
            SimpleDate {
                year: 1970,
                month: 1,
                day: 1
            }
        );
        // 2024-02-29 is 19782 days after 1970-01-01
        assert_eq!(
            utc_date_from_unix_days(19_782),
            SimpleDate {
                year: 2024,
                month: 2,
                day: 29
            }
        );
        // 2026-12-18 is 20805 days after 1970-01-01
        assert_eq!(
            utc_date_from_unix_days(20_805),
            SimpleDate {
                year: 2026,
                month: 12,
                day: 18
            }
        );
        let today = current_utc_date();
        assert!(today.year >= 2025);
    }
}
