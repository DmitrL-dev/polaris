//! Prepared pure layout/writer fixtures only, NOT_RUN. No native integration.
use super::*;

fn source_bytes() -> (Vec<u8>, Vec<u8>) {
    let mut field=Vec::with_capacity(43); field.extend_from_slice(b"C1FLD001");
    field.extend_from_slice(&[0,0xff,0x80,0,0xc0,0x7f]);
    let mut attractor=Vec::with_capacity(47); attractor.extend_from_slice(b"C1ATM001");
    attractor.extend_from_slice(&[0xfe,0,0xa5,0x7f,0,1,0]);
    assert!(field.capacity()>field.len()); assert!(attractor.capacity()>attractor.len());
    (field,attractor)
}
fn parts(value: &Vec<u8>) -> Parts<'_> { (value.as_slice(),value.capacity(),value.as_ptr() as usize) }
fn word(bytes: &[u8], offset: usize) -> u64 {
    u64::from_le_bytes(bytes[offset..offset+8].try_into().unwrap())
}

#[test]
fn saved_image_wire_independent_decode_three_cycles_and_same_boundary_repeat() {
    let (field,attractor)=source_bytes();
    let original=(field.clone(),attractor.clone(),field.capacity(),attractor.capacity(),field.as_ptr() as usize,attractor.as_ptr() as usize);
    for cycle in [93,94,95] {
        let sizes=layout(cycle,parts(&field),parts(&attractor)).unwrap().sizes;
        assert_eq!(sizes.bytes,56+field.len()+attractor.len()); assert_eq!(sizes.identity_words,2);
        let mut bytes=vec![0xa5;sizes.bytes];let mut ids=[usize::MAX;2];
        let frame=write_parts(cycle,parts(&field),parts(&attractor),&mut bytes,&mut ids).unwrap();
        assert_eq!(frame.organism_cycle,cycle);assert_eq!(&frame.bytes[..8],b"C1SIC001");
        assert_eq!(word(frame.bytes,8),7);assert_eq!(word(frame.bytes,16),cycle as u64);
        assert_eq!(word(frame.bytes,24),field.len() as u64);assert_eq!(word(frame.bytes,32),field.capacity() as u64);
        assert_eq!(word(frame.bytes,40),attractor.len() as u64);assert_eq!(word(frame.bytes,48),attractor.capacity() as u64);
        assert_eq!(&frame.bytes[56..56+field.len()],field.as_slice());
        assert_eq!(&frame.bytes[56+field.len()..],attractor.as_slice());
        assert_eq!(frame.identities,[field.as_ptr() as usize,attractor.as_ptr() as usize]);
        let previous=frame.bytes.to_vec();let identities=frame.identities.to_vec();
        bytes.fill(0x5a);ids.fill(123);
        let repeat=write_parts(cycle,parts(&field),parts(&attractor),&mut bytes,&mut ids).unwrap();
        assert_eq!(repeat.bytes,previous);assert_eq!(repeat.identities,identities);
        assert_eq!((&field,&attractor,field.capacity(),attractor.capacity(),field.as_ptr() as usize,attractor.as_ptr() as usize),
            (&original.0,&original.1,original.2,original.3,original.4,original.5));
    }
}

#[test]
fn saved_image_exact_caller_lengths_refuse_short_and_long_before_writes() {
    let (field,attractor)=source_bytes();let sizes=layout(93,parts(&field),parts(&attractor)).unwrap().sizes;
    let original=(field.clone(),attractor.clone());
    for (b,i) in [(sizes.bytes-1,2),(sizes.bytes+1,2),(sizes.bytes,1),(sizes.bytes,3)] {
        let mut bytes=vec![0x5a;b];let mut ids=vec![123;i];
        assert_eq!(write_parts(93,parts(&field),parts(&attractor),&mut bytes,&mut ids).err(),Some(C1SavedImageControlError::LengthMismatch));
        assert!(bytes.iter().all(|v|*v==0x5a));assert!(ids.iter().all(|v|*v==123));
        assert_eq!((&field,&attractor),(&original.0,&original.1));
    }
}

#[test]
fn saved_image_invalid_parts_preserve_valid_sized_sentinels_without_large_allocations() {
    for case in 0..10 {
        let (mut field,mut attractor)=source_bytes();
        // Valid output lengths are fixed BEFORE any metadata/prefix corruption.
        let sizes=layout(93,parts(&field),parts(&attractor)).unwrap().sizes;
        let mut cycle=93;let mut field_capacity=field.capacity();let mut attractor_capacity=attractor.capacity();
        let expected=match case {
            0=>{cycle=92;C1SavedImageControlError::Cycle},
            1=>{cycle=96;C1SavedImageControlError::Cycle},
            2=>{field[0]=0;C1SavedImageControlError::ImageHeader},
            3=>{attractor[0]=0;C1SavedImageControlError::ImageHeader},
            4=>{field_capacity=field.len()-1;C1SavedImageControlError::CapacityMismatch},
            5=>{attractor_capacity=attractor.len()-1;C1SavedImageControlError::CapacityMismatch},
            6=>{field_capacity=LIMIT+1;C1SavedImageControlError::Budget},
            7=>{attractor_capacity=LIMIT+1;C1SavedImageControlError::Budget},
            8=>{field_capacity=LIMIT/2+1;attractor_capacity=LIMIT/2;C1SavedImageControlError::Budget},
            _=>C1SavedImageControlError::ImageHeader,
        };
        let f=if case==9 {&field[..7]} else {field.as_slice()};
        let fp=(f,field_capacity,field.as_ptr() as usize);
        let ap=(attractor.as_slice(),attractor_capacity,attractor.as_ptr() as usize);
        let damaged=(field.clone(),attractor.clone(),field.capacity(),attractor.capacity(),fp.2,ap.2);
        let mut bytes=vec![0x5a;sizes.bytes];let mut ids=[123;2];
        assert_eq!(write_parts(cycle,fp,ap,&mut bytes,&mut ids).err(),Some(expected));
        assert!(bytes.iter().all(|v|*v==0x5a));assert_eq!(ids,[123;2]);
        assert_eq!((&field,&attractor,field.capacity(),attractor.capacity(),field.as_ptr() as usize,attractor.as_ptr() as usize),
            (&damaged.0,&damaged.1,damaged.2,damaged.3,damaged.4,damaged.5));
        assert_eq!((fp.1,ap.1),(field_capacity,attractor_capacity));
    }
}

#[test]
fn saved_image_checked_output_budget_and_overflow_do_not_allocate_large_buffers() {
    let identity_bytes=2*std::mem::size_of::<usize>();
    let payload=LIMIT-56-identity_bytes;
    assert_eq!(output_sizes(payload,0),Ok(C1SavedImageControlSizes { bytes:LIMIT-identity_bytes,identity_words:2 }));
    assert_eq!(output_sizes(payload,1).err(),Some(C1SavedImageControlError::Budget));
    assert_eq!(output_sizes(usize::MAX,0).err(),Some(C1SavedImageControlError::Overflow));
    assert_eq!(output_sizes(usize::MAX-56,1).err(),Some(C1SavedImageControlError::Overflow));
    assert_eq!(output_sizes(0,usize::MAX).err(),Some(C1SavedImageControlError::Overflow));
}
