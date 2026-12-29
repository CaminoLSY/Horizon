//! Canonical binary event encoding and the SHA-256 hash chain used as the audit log.
//!
//! The byte layout is fixed and versioned by [`DOMAIN_SEPARATOR`]:
//!
//! ```text
//! chain_0 = SHA256(b"horizon-lob-audit-v1")                       (32 bytes)
//! msg_i   = seq            u64 little-endian
//!         || event_tag    u8   (1 = limit, 2 = cancel)
//!         || side         u8   (0 = buy, 1 = sell, 0xFF = cancel)
//!         || price_ticks  i64 little-endian (0 for cancel)
//!         || qty          i64 little-endian (0 for cancel)
//!         || order_id     u64 little-endian
//!         || num_fills    u32 little-endian
//!         || num_fills x (maker_order_id u64, taker_order_id u64,
//!                        price_ticks i64, qty i64) little-endian
//!         || cancelled_qty u64 little-endian
//! chain_{i+1} = SHA256(chain_i || msg_i)
//! ```
//!
//! The pure-Python reference in `src/limit_order_book_audit/reference.py` implements the same
//! layout with `struct.pack` and `hashlib.sha256`; tests assert byte-identical digests.

use sha2::{Digest, Sha256};

/// Domain separator for format version 1 of the audit log.
pub const DOMAIN_SEPARATOR: &[u8] = b"horizon-lob-audit-v1";
pub const EVENT_TAG_LIMIT: u8 = 1;
pub const EVENT_TAG_CANCEL: u8 = 2;
pub const SIDE_BUY_BYTE: u8 = 0;
pub const SIDE_SELL_BYTE: u8 = 1;
pub const SIDE_CANCEL_BYTE: u8 = 0xFF;

/// Bytes contributed by the fixed event header and the trailing `cancelled_qty`.
pub const EVENT_FIXED_BYTES: usize = 8 + 1 + 1 + 8 + 8 + 8 + 4 + 8;
/// Bytes contributed by one fill.
pub const FILL_BYTES: usize = 8 + 8 + 8 + 8;

/// One executed trade. `price_ticks` is always the resting (maker) order's price.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fill {
    pub maker_order_id: u64,
    pub taker_order_id: u64,
    pub price_ticks: i64,
    pub qty: i64,
}

/// Fields of a processed input event that enter the canonical encoding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EventHeader {
    pub seq: u64,
    pub event_tag: u8,
    pub side: u8,
    pub price_ticks: i64,
    pub qty: i64,
    pub order_id: u64,
}

/// Append the canonical little-endian encoding of one processed event to `out`.
pub fn encode_event(header: &EventHeader, fills: &[Fill], cancelled_qty: u64, out: &mut Vec<u8>) {
    out.extend_from_slice(&header.seq.to_le_bytes());
    out.push(header.event_tag);
    out.push(header.side);
    out.extend_from_slice(&header.price_ticks.to_le_bytes());
    out.extend_from_slice(&header.qty.to_le_bytes());
    out.extend_from_slice(&header.order_id.to_le_bytes());
    out.extend_from_slice(&(fills.len() as u32).to_le_bytes());
    for fill in fills {
        out.extend_from_slice(&fill.maker_order_id.to_le_bytes());
        out.extend_from_slice(&fill.taker_order_id.to_le_bytes());
        out.extend_from_slice(&fill.price_ticks.to_le_bytes());
        out.extend_from_slice(&fill.qty.to_le_bytes());
    }
    out.extend_from_slice(&cancelled_qty.to_le_bytes());
}

/// Convenience wrapper returning the canonical message as an owned byte vector.
pub fn encode_event_vec(header: &EventHeader, fills: &[Fill], cancelled_qty: u64) -> Vec<u8> {
    let mut out = Vec::with_capacity(EVENT_FIXED_BYTES + FILL_BYTES * fills.len());
    encode_event(header, fills, cancelled_qty, &mut out);
    out
}

/// SHA-256 digest of the domain separator: the state before any event is processed.
pub fn initial_state() -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(DOMAIN_SEPARATOR);
    hasher.finalize().into()
}

/// Lowercase hexadecimal rendering of a 32-byte digest.
pub fn to_hex(digest: &[u8; 32]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(64);
    for byte in digest {
        out.push(HEX[(byte >> 4) as usize] as char);
        out.push(HEX[(byte & 0x0F) as usize] as char);
    }
    out
}

/// Rolling SHA-256 hash chain. When `enabled` is false, [`HashChain::advance`] is a no-op so the
/// same matching core can be benchmarked with and without the audit trail.
#[derive(Clone, Debug)]
pub struct HashChain {
    state: [u8; 32],
    enabled: bool,
    scratch: Vec<u8>,
}

impl HashChain {
    pub fn new(enabled: bool) -> Self {
        Self {
            state: initial_state(),
            enabled,
            scratch: Vec::with_capacity(128),
        }
    }

    pub fn is_enabled(&self) -> bool {
        self.enabled
    }

    /// Current 32-byte chain value. Equals the initial state when hashing is disabled.
    pub fn state(&self) -> [u8; 32] {
        self.state
    }

    /// Hex rendering of the current chain value, or an empty string when hashing is disabled.
    pub fn hex(&self) -> String {
        if self.enabled {
            to_hex(&self.state)
        } else {
            String::new()
        }
    }

    /// `chain_{i+1} = SHA256(chain_i || msg_i)`.
    pub fn advance(&mut self, header: &EventHeader, fills: &[Fill], cancelled_qty: u64) {
        if !self.enabled {
            return;
        }
        self.scratch.clear();
        encode_event(header, fills, cancelled_qty, &mut self.scratch);
        let mut hasher = Sha256::new();
        hasher.update(self.state);
        hasher.update(&self.scratch);
        self.state = hasher.finalize().into();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const INITIAL_HEX: &str = "11b126cb0ecfb40b6104d9d472a17aa372ea3cfbfbd8628557e7cdb89468e1ff";

    fn header_limit() -> EventHeader {
        EventHeader {
            seq: 7,
            event_tag: EVENT_TAG_LIMIT,
            side: SIDE_BUY_BYTE,
            price_ticks: 100,
            qty: 5,
            order_id: 3,
        }
    }

    #[test]
    fn initial_state_matches_known_digest() {
        let state = initial_state();
        assert_eq!(to_hex(&state), INITIAL_HEX);
        assert_eq!(HashChain::new(true).hex(), INITIAL_HEX);
        assert_eq!(HashChain::new(false).hex(), "");
    }

    #[test]
    fn canonical_message_layout_is_little_endian_and_fixed() {
        let fills = [
            Fill {
                maker_order_id: 1,
                taker_order_id: 3,
                price_ticks: 99,
                qty: 2,
            },
            Fill {
                maker_order_id: 2,
                taker_order_id: 3,
                price_ticks: 100,
                qty: 3,
            },
        ];
        let msg = encode_event_vec(&header_limit(), &fills, 0);
        assert_eq!(msg.len(), EVENT_FIXED_BYTES + 2 * FILL_BYTES);

        let mut expected = Vec::new();
        expected.extend_from_slice(&7u64.to_le_bytes());
        expected.push(1);
        expected.push(0);
        expected.extend_from_slice(&100i64.to_le_bytes());
        expected.extend_from_slice(&5i64.to_le_bytes());
        expected.extend_from_slice(&3u64.to_le_bytes());
        expected.extend_from_slice(&2u32.to_le_bytes());
        expected.extend_from_slice(&1u64.to_le_bytes());
        expected.extend_from_slice(&3u64.to_le_bytes());
        expected.extend_from_slice(&99i64.to_le_bytes());
        expected.extend_from_slice(&2i64.to_le_bytes());
        expected.extend_from_slice(&2u64.to_le_bytes());
        expected.extend_from_slice(&3u64.to_le_bytes());
        expected.extend_from_slice(&100i64.to_le_bytes());
        expected.extend_from_slice(&3i64.to_le_bytes());
        expected.extend_from_slice(&0u64.to_le_bytes());
        assert_eq!(msg, expected);
    }

    #[test]
    fn cancel_message_uses_sentinel_byte() {
        let header = EventHeader {
            seq: 0,
            event_tag: EVENT_TAG_CANCEL,
            side: SIDE_CANCEL_BYTE,
            price_ticks: 0,
            qty: 0,
            order_id: 42,
        };
        let msg = encode_event_vec(&header, &[], 0);
        assert_eq!(msg.len(), EVENT_FIXED_BYTES);
        assert_eq!(msg[8], 2);
        assert_eq!(msg[9], 0xFF);
    }

    #[test]
    fn chain_matches_manual_sha256_of_concatenation() {
        let header = header_limit();
        let fills = [Fill {
            maker_order_id: 1,
            taker_order_id: 3,
            price_ticks: 99,
            qty: 2,
        }];
        let mut chain = HashChain::new(true);
        chain.advance(&header, &fills, 0);

        let msg = encode_event_vec(&header, &fills, 0);
        let mut manual = Sha256::new();
        manual.update(initial_state());
        manual.update(&msg);
        let expected: [u8; 32] = manual.finalize().into();
        assert_eq!(chain.state(), expected);
    }

    #[test]
    fn disabled_chain_never_advances() {
        let mut chain = HashChain::new(false);
        chain.advance(&header_limit(), &[], 0);
        assert_eq!(chain.state(), initial_state());
        assert_eq!(chain.hex(), "");
    }
}
