//! Reject impossible work before an epoch, invocation or native charge is opened.
pub(super) fn check(cycle:usize,expected:usize,count:usize,dead:bool)->Result<(), &'static str> {
    if cycle!=expected {return Err("stale expected cycle");}
    if dead {return Err("dead history cannot be restarted");}
    if !(1..=128).contains(&count) {return Err("run count outside1..128");}
    if cycle>=400 || count>400-cycle {return Err("run exceeds funded horizon; no epoch entry");}
    Ok(())
}
#[cfg(test)] mod tests {
    use super::check;
    #[test] fn admission_boundaries() {
        let cases=[(0,0,128,false,true),(272,272,128,false,true),(390,390,10,false,true),
            (399,399,1,false,true),(390,390,11,false,false),(400,400,1,false,false),
            (0,0,0,false,false),(0,0,129,false,false),(12,11,1,false,false),
            (20,20,1,true,false),(usize::MAX,usize::MAX,1,false,false)];
        for (cycle,expected,count,dead,accepted) in cases {assert_eq!(check(cycle,expected,count,dead).is_ok(),accepted,"{cycle}/{expected}/{count}/{dead}");}
    }
}
