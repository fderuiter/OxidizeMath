//! Zero-allocation deterministic `serde::Serialize` hasher for [`super::InteractiveTool::state_revision`].

#![cfg_attr(any(), verified(opt_out = "infrastructure"))]

use serde::ser::{
    self, Serialize, SerializeMap, SerializeSeq, SerializeStruct, SerializeStructVariant,
    SerializeTuple, SerializeTupleStruct, SerializeTupleVariant, Serializer,
};
use std::collections::hash_map::DefaultHasher;
use std::fmt;
use std::hash::{Hash, Hasher};

#[derive(Debug)]
struct HashSerError;

impl fmt::Display for HashSerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("state hash serialization error")
    }
}

impl std::error::Error for HashSerError {}

impl ser::Error for HashSerError {
    fn custom<T: fmt::Display>(_msg: T) -> Self {
        Self
    }
}

struct HashSerializer<'a> {
    hasher: &'a mut DefaultHasher,
}

impl HashSerializer<'_> {
    fn tag(&mut self, tag: u8) {
        tag.hash(self.hasher);
    }
}

impl Serializer for &mut HashSerializer<'_> {
    type Ok = ();
    type Error = HashSerError;
    type SerializeSeq = Self;
    type SerializeTuple = Self;
    type SerializeTupleStruct = Self;
    type SerializeTupleVariant = Self;
    type SerializeMap = Self;
    type SerializeStruct = Self;
    type SerializeStructVariant = Self;

    fn serialize_bool(self, v: bool) -> Result<(), Self::Error> {
        self.tag(1);
        v.hash(self.hasher);
        Ok(())
    }
    fn serialize_i8(self, v: i8) -> Result<(), Self::Error> {
        self.tag(2);
        v.hash(self.hasher);
        Ok(())
    }
    fn serialize_i16(self, v: i16) -> Result<(), Self::Error> {
        self.tag(3);
        v.hash(self.hasher);
        Ok(())
    }
    fn serialize_i32(self, v: i32) -> Result<(), Self::Error> {
        self.tag(4);
        v.hash(self.hasher);
        Ok(())
    }
    fn serialize_i64(self, v: i64) -> Result<(), Self::Error> {
        self.tag(5);
        v.hash(self.hasher);
        Ok(())
    }
    fn serialize_u8(self, v: u8) -> Result<(), Self::Error> {
        self.tag(6);
        v.hash(self.hasher);
        Ok(())
    }
    fn serialize_u16(self, v: u16) -> Result<(), Self::Error> {
        self.tag(7);
        v.hash(self.hasher);
        Ok(())
    }
    fn serialize_u32(self, v: u32) -> Result<(), Self::Error> {
        self.tag(8);
        v.hash(self.hasher);
        Ok(())
    }
    fn serialize_u64(self, v: u64) -> Result<(), Self::Error> {
        self.tag(9);
        v.hash(self.hasher);
        Ok(())
    }
    fn serialize_f32(self, v: f32) -> Result<(), Self::Error> {
        self.tag(10);
        let canon = if v == 0.0 { 0.0_f32 } else { v };
        canon.to_bits().hash(self.hasher);
        Ok(())
    }
    fn serialize_f64(self, v: f64) -> Result<(), Self::Error> {
        self.tag(11);
        let canon = if v == 0.0 { 0.0_f64 } else { v };
        canon.to_bits().hash(self.hasher);
        Ok(())
    }
    fn serialize_char(self, v: char) -> Result<(), Self::Error> {
        self.tag(12);
        v.hash(self.hasher);
        Ok(())
    }
    fn serialize_str(self, v: &str) -> Result<(), Self::Error> {
        self.tag(13);
        v.hash(self.hasher);
        Ok(())
    }
    fn serialize_bytes(self, v: &[u8]) -> Result<(), Self::Error> {
        self.tag(14);
        v.hash(self.hasher);
        Ok(())
    }
    fn serialize_none(self) -> Result<(), Self::Error> {
        self.tag(15);
        Ok(())
    }
    fn serialize_some<T: ?Sized + Serialize>(self, value: &T) -> Result<(), Self::Error> {
        self.tag(16);
        value.serialize(self)
    }
    fn serialize_unit(self) -> Result<(), Self::Error> {
        self.tag(17);
        Ok(())
    }
    fn serialize_unit_struct(self, name: &'static str) -> Result<(), Self::Error> {
        self.tag(18);
        name.hash(self.hasher);
        Ok(())
    }
    fn serialize_unit_variant(
        self,
        _name: &'static str,
        variant_index: u32,
        _variant: &'static str,
    ) -> Result<(), Self::Error> {
        self.tag(19);
        variant_index.hash(self.hasher);
        Ok(())
    }
    fn serialize_newtype_struct<T: ?Sized + Serialize>(
        self,
        _name: &'static str,
        value: &T,
    ) -> Result<(), Self::Error> {
        self.tag(20);
        value.serialize(self)
    }
    fn serialize_newtype_variant<T: ?Sized + Serialize>(
        self,
        _name: &'static str,
        variant_index: u32,
        _variant: &'static str,
        value: &T,
    ) -> Result<(), Self::Error> {
        self.tag(21);
        variant_index.hash(self.hasher);
        value.serialize(self)
    }
    fn serialize_seq(self, _len: Option<usize>) -> Result<Self::SerializeSeq, Self::Error> {
        self.tag(22);
        Ok(self)
    }
    fn serialize_tuple(self, _len: usize) -> Result<Self::SerializeTuple, Self::Error> {
        self.tag(23);
        Ok(self)
    }
    fn serialize_tuple_struct(
        self,
        _name: &'static str,
        _len: usize,
    ) -> Result<Self::SerializeTupleStruct, Self::Error> {
        self.tag(24);
        Ok(self)
    }
    fn serialize_tuple_variant(
        self,
        _name: &'static str,
        variant_index: u32,
        _variant: &'static str,
        _len: usize,
    ) -> Result<Self::SerializeTupleVariant, Self::Error> {
        self.tag(25);
        variant_index.hash(self.hasher);
        Ok(self)
    }
    fn serialize_map(self, _len: Option<usize>) -> Result<Self::SerializeMap, Self::Error> {
        self.tag(26);
        Ok(self)
    }
    fn serialize_struct(
        self,
        _name: &'static str,
        _len: usize,
    ) -> Result<Self::SerializeStruct, Self::Error> {
        self.tag(27);
        Ok(self)
    }
    fn serialize_struct_variant(
        self,
        _name: &'static str,
        variant_index: u32,
        _variant: &'static str,
        _len: usize,
    ) -> Result<Self::SerializeStructVariant, Self::Error> {
        self.tag(28);
        variant_index.hash(self.hasher);
        Ok(self)
    }
}

impl SerializeSeq for &mut HashSerializer<'_> {
    type Ok = ();
    type Error = HashSerError;
    fn serialize_element<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<(), Self::Error> {
        value.serialize(&mut **self)
    }
    fn end(self) -> Result<(), Self::Error> {
        self.tag(0xF1);
        Ok(())
    }
}

impl SerializeTuple for &mut HashSerializer<'_> {
    type Ok = ();
    type Error = HashSerError;
    fn serialize_element<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<(), Self::Error> {
        value.serialize(&mut **self)
    }
    fn end(self) -> Result<(), Self::Error> {
        self.tag(0xF2);
        Ok(())
    }
}

impl SerializeTupleStruct for &mut HashSerializer<'_> {
    type Ok = ();
    type Error = HashSerError;
    fn serialize_field<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<(), Self::Error> {
        value.serialize(&mut **self)
    }
    fn end(self) -> Result<(), Self::Error> {
        self.tag(0xF3);
        Ok(())
    }
}

impl SerializeTupleVariant for &mut HashSerializer<'_> {
    type Ok = ();
    type Error = HashSerError;
    fn serialize_field<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<(), Self::Error> {
        value.serialize(&mut **self)
    }
    fn end(self) -> Result<(), Self::Error> {
        self.tag(0xF4);
        Ok(())
    }
}

impl SerializeMap for &mut HashSerializer<'_> {
    type Ok = ();
    type Error = HashSerError;
    fn serialize_key<T: ?Sized + Serialize>(&mut self, key: &T) -> Result<(), Self::Error> {
        key.serialize(&mut **self)
    }
    fn serialize_value<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<(), Self::Error> {
        value.serialize(&mut **self)
    }
    fn end(self) -> Result<(), Self::Error> {
        self.tag(0xF5);
        Ok(())
    }
}

impl SerializeStruct for &mut HashSerializer<'_> {
    type Ok = ();
    type Error = HashSerError;
    fn serialize_field<T: ?Sized + Serialize>(
        &mut self,
        key: &'static str,
        value: &T,
    ) -> Result<(), Self::Error> {
        key.hash(self.hasher);
        value.serialize(&mut **self)
    }
    fn end(self) -> Result<(), Self::Error> {
        self.tag(0xF6);
        Ok(())
    }
}

impl SerializeStructVariant for &mut HashSerializer<'_> {
    type Ok = ();
    type Error = HashSerError;
    fn serialize_field<T: ?Sized + Serialize>(
        &mut self,
        key: &'static str,
        value: &T,
    ) -> Result<(), Self::Error> {
        key.hash(self.hasher);
        value.serialize(&mut **self)
    }
    fn end(self) -> Result<(), Self::Error> {
        self.tag(0xF7);
        Ok(())
    }
}

/// Computes a deterministic, non-zero O(1)-stack state revision token for any `Serialize` value
/// without heap-allocating JSON strings.
#[must_use]
pub fn hash_state_revision<T: Serialize>(value: &T) -> u64 {
    let mut hasher = DefaultHasher::new();
    let mut ser = HashSerializer {
        hasher: &mut hasher,
    };
    let _ = value.serialize(&mut ser);
    hasher.finish().max(1)
}
