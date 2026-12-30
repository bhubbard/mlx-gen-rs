use mlx_gen::config::task::TaskType;
use mlx_gen::pipeline::router::{GenerationRequest, TaskRouter};
use std::path::PathBuf;

#[test]
fn test_wan_text_to_video_inference() {
    let req = GenerationRequest {
        model: "wan2.2-ti2v-5b".to_string(),
        task: TaskType::Auto,
        prompt: "A soaring eagle over snow-capped mountains".to_string(),
        negative_prompt: None,
        images: vec![],
        videos: vec![],
        reference_images: vec![],
        mask: None,
        video_mask: None,
        width: None,
        height: None,
        frames: None,
        fps: None,
        steps: None,
        guidance: None,
        seed: Some(42),
        flow_shift: None,
        output_path: PathBuf::from("output.mp4"),
        low_ram: false,
        stream_blocks: false,
        json_events: false,
    };

    let route = TaskRouter::resolve(&req).expect("Failed to resolve route");
    assert_eq!(route.task, TaskType::TextToVideo);
    assert_eq!(route.target_width, 832);
    assert_eq!(route.target_height, 480);
    assert_eq!(route.target_frames, Some(81));
    assert_eq!(route.target_fps, Some(16.0));
    assert_eq!(route.flow_shift, Some(3.0));
}

#[test]
fn test_wan_image_to_video_inference() {
    let req = GenerationRequest {
        model: "wan2.2-ti2v-5b".to_string(),
        task: TaskType::Auto,
        prompt: "Animate waves moving".to_string(),
        negative_prompt: None,
        images: vec![PathBuf::from("beach.png")],
        videos: vec![],
        reference_images: vec![],
        mask: None,
        video_mask: None,
        width: Some(1280),
        height: Some(720),
        frames: Some(49),
        fps: Some(24.0),
        steps: Some(30),
        guidance: Some(5.0),
        seed: None,
        flow_shift: None,
        output_path: PathBuf::from("beach.mp4"),
        low_ram: false,
        stream_blocks: false,
        json_events: false,
    };

    let route = TaskRouter::resolve(&req).expect("Failed to resolve route");
    assert_eq!(route.task, TaskType::ImageToVideo);
    assert_eq!(route.target_width, 1280);
    assert_eq!(route.target_height, 720);
    assert_eq!(route.target_frames, Some(49));
    assert_eq!(route.target_fps, Some(24.0));
    assert_eq!(route.target_steps, 30);
}

#[test]
fn test_flux_schnell_routing() {
    let req = GenerationRequest {
        model: "flux-schnell".to_string(),
        task: TaskType::Auto,
        prompt: "Futuristic city skyline at sunset".to_string(),
        negative_prompt: None,
        images: vec![],
        videos: vec![],
        reference_images: vec![],
        mask: None,
        video_mask: None,
        width: None,
        height: None,
        frames: None,
        fps: None,
        steps: None,
        guidance: None,
        seed: None,
        flow_shift: None,
        output_path: PathBuf::from("city.png"),
        low_ram: false,
        stream_blocks: false,
        json_events: false,
    };

    let route = TaskRouter::resolve(&req).expect("Failed to resolve route");
    assert_eq!(route.task, TaskType::TextToImage);
    assert_eq!(route.target_steps, 4);
    assert_eq!(route.target_width, 1024);
    assert_eq!(route.target_height, 1024);
}

fn base_req(model: &str) -> GenerationRequest {
    GenerationRequest {
        model: model.to_string(),
        task: TaskType::Auto,
        prompt: "test prompt".to_string(),
        negative_prompt: None,
        images: vec![],
        videos: vec![],
        reference_images: vec![],
        mask: None,
        video_mask: None,
        width: None,
        height: None,
        frames: None,
        fps: None,
        steps: None,
        guidance: None,
        seed: None,
        flow_shift: None,
        output_path: PathBuf::from("out.png"),
        low_ram: false,
        stream_blocks: false,
        json_events: false,
    }
}

#[test]
fn test_flux3_klein_distilled_and_base_routing() {
    let distilled = TaskRouter::resolve(&base_req("flux3-image-klein")).expect("flux3 distilled");
    assert_eq!(distilled.task, TaskType::TextToImage);
    assert_eq!(distilled.target_steps, 16);
    assert_eq!(distilled.target_guidance, 1.0);
    assert!(distilled.descriptor.supports_lora);
    assert!(distilled.descriptor.supports_reference_images);

    let mut neg_req = base_req("flux3-image-klein");
    neg_req.negative_prompt = Some("blurry".to_string());
    assert!(TaskRouter::resolve(&neg_req).is_err());

    let mut base_neg_req = base_req("flux3-image-klein-base");
    base_neg_req.negative_prompt = Some("blurry".to_string());
    let base_route = TaskRouter::resolve(&base_neg_req).expect("flux3 base accepts negative prompt");
    assert_eq!(base_route.target_steps, 50);
    assert_eq!(base_route.target_guidance, 4.0);

    let mut ref_req = base_req("flux3-image-klein");
    ref_req.reference_images = (0..10).map(|i| PathBuf::from(format!("ref_{i}.png"))).collect();
    let ref_route = TaskRouter::resolve(&ref_req).expect("10 references allowed");
    assert_eq!(ref_route.task, TaskType::ImageToImage);

    ref_req.reference_images.push(PathBuf::from("ref_10.png"));
    assert!(TaskRouter::resolve(&ref_req).is_err(), "11 references must be rejected");
}

#[test]
fn test_flux3_unsupported_sibling_names_rejected() {
    assert!(TaskRouter::resolve(&base_req("black-forest-labs/FLUX.3-image-klein-pup")).is_err());
    assert!(TaskRouter::resolve(&base_req("black-forest-labs/FLUX.3-dev")).is_err());
}

#[test]
fn test_bonsai_image_routing() {
    let route = TaskRouter::resolve(&base_req("prism-ml/bonsai-image-ternary-4B-mlx-2bit"))
        .expect("bonsai ternary should resolve");
    assert_eq!(route.descriptor.handle, "bonsai-image-ternary");
    assert_eq!(route.task, TaskType::TextToImage);
    assert_eq!(route.target_steps, 4);
    assert!(!route.descriptor.supports_lora);
}

#[test]
fn test_local_model_identified_by_own_folder_never_parent() {
    // Parent directory says flux2, but own folder is flux3-image-klein -> must resolve to flux3-image-klein
    let route = TaskRouter::resolve(&base_req("/Users/test/flux2/flux3-image-klein"))
        .expect("own folder resolves");
    assert_eq!(route.descriptor.handle, "flux3-image-klein");

    // Parent directory says flux-schnell, but own folder is unknown -> must NOT match parent
    assert!(TaskRouter::resolve(&base_req("/Users/test/flux-schnell/custom-weights")).is_err());

    // Hugging Face cache path resolves by models--org--repo
    let hf_cache = "/Users/test/.cache/huggingface/hub/models--prism-ml--bonsai-image-ternary-4B-mlx-2bit/snapshots/deadbeef";
    let hf_route = TaskRouter::resolve(&base_req(hf_cache)).expect("HF cache path resolves");
    assert_eq!(hf_route.descriptor.handle, "bonsai-image-ternary");
}
