// Only in unit test builds. Test scope is thread-local and defaults disabled.
#[derive(Clone, Copy)]
enum DotNode9Arm { Untouched, Sham, Remove }
type DotNode9Witness = (Vec<u8>,Vec<u8>,Vec<u8>);
std::thread_local! {
    static DOT_NODE9: std::cell::RefCell<Option<(DotNode9Arm,Option<DotNode9Witness>)>> = const {std::cell::RefCell::new(None)};
}
fn dot_node9_before_choice(ag:&mut Agent,o:&Obs){
    DOT_NODE9.with(|slot|{
        let mut slot=slot.borrow_mut();
        let Some((arm,seen))=slot.as_mut() else{return};
        assert!(seen.is_none() && o.t==654 && o.node==2 && ag.srcs[9].is_some());
        fn bytes(a:&Agent)->Vec<u8>{let mut v=Vec::new();ciborium::into_writer(a,&mut v).unwrap();v}
        let old=ag.srcs[9].clone();
        let before=bytes(ag);
        match arm {
            DotNode9Arm::Untouched=>{},
            DotNode9Arm::Sham=>{let out=ag.srcs[9].take();ag.srcs[9]=out;},
            DotNode9Arm::Remove=>{ag.srcs[9]=None;}
        }
        let after=bytes(ag);
        let selected=std::mem::replace(&mut ag.srcs[9],old);
        let restored=bytes(ag);
        ag.srcs[9]=selected;
        assert_eq!(before,restored,"something beyond srcs[9] changed");
        *seen=Some((before,after,restored));
    });
}
pub(super) fn dot_node9_arm(arm:&str){
    DOT_NODE9.with(|slot|{
        let arm=match arm{
            "untouched"=>DotNode9Arm::Untouched,"sham"=>DotNode9Arm::Sham,
            "remove"=>DotNode9Arm::Remove,_=>panic!("unknown node9 arm"),
        };
        assert!(slot.replace(Some((arm,None))).is_none());
    });
}
pub(super) fn dot_node9_disarm()->DotNode9Witness{
    DOT_NODE9.with(|slot|slot.take().unwrap().1.expect("one pre-choice witness"))
}
