// Shared by the actual resident Image and the isolated saved-data qualification.
impl Image {
    fn validate_thinking(&self)->Result<(),String> {
        if let Some(s)=&self.thinking_v1 {
            require(self.executor_profile_v1.as_deref()==Some(intent_executor::TIMED_PROFILE),"Think requires timed Image")?;
            s.validate_owner(self.identity,self.generation,self.cycle)?;
        }
        Ok(())
    }
    fn next_thinking(&self,event:&Value)->Result<Option<native_think::State>,String> {
        self.validate_thinking()?;
        require(event["cycle"]==self.cycle+1 && event["identity"]==hex(&self.identity)
            && event["epoch"]==self.generation && event["previous_sha256"]==hex(&self.history_sha256),
            "Think event/Image anchor")?;
        native_think::next_for_event(&self.thinking_v1,event)
    }
    fn settled_thinking(&self,r:&native_think::Settlement)->Result<Image,String> {
        require(self.cenv_v1.is_none(),"CENV1 new Think settlement is HOLD")?;
        self.validate_thinking()?;
        require(r.mode==self.thinking_window_v1.as_ref().and_then(|w|w.mode()),"settlement/window mode conflict")?;
        require(r.before_image_sha==graph::GraphLife::checkpoint_hash(&self2_work::cbor(self)?),"settlement exact Image")?;
        let mut next:Image=self2_work::decode(&self2_work::cbor(self)?)?;
        next.thinking_v1=Some(r.apply(self.thinking_v1.as_ref().ok_or("no Think state")?)?);
        next.validate_thinking()?;
        Ok(next)
    }
}
