import { Qwen3_5ForConditionalGeneration, Qwen3_5ForCausalLM, AutoProcessor, AutoTokenizer, RawImage } from "../../../src/transformers.js";

import { MAX_MODEL_LOAD_TIME, MAX_TEST_EXECUTION_TIME, MAX_MODEL_DISPOSE_TIME, DEFAULT_MODEL_OPTIONS } from "../../init.js";

export default () => {
  const CONVERSATION = [
    {
      role: "user",
      content: [{ type: "text", text: "Hello" }],
    },
  ];

  const CONVERSATION_WITH_IMAGE = [
    {
      role: "user",
      content: [{ type: "image" }, { type: "text", text: "Describe this image." }],
    },
  ];

  // Empty white image
  const dims = [224, 224, 3];
  const image = new RawImage(new Uint8ClampedArray(dims[0] * dims[1] * dims[2]).fill(255), ...dims);

  describe("Qwen3_5ForConditionalGeneration", () => {
    const model_id = "onnx-internal-testing/tiny-random-Qwen3_5ForConditionalGeneration";

    /** @type {Qwen3_5ForConditionalGeneration} */
    let model;
    /** @type {AutoProcessor} */
    let processor;
    beforeAll(async () => {
      model = await Qwen3_5ForConditionalGeneration.from_pretrained(model_id, DEFAULT_MODEL_OPTIONS);
      processor = await AutoProcessor.from_pretrained(model_id);
    }, MAX_MODEL_LOAD_TIME);

    it(
      "forward",
      async () => {
        const text = processor.apply_chat_template(CONVERSATION_WITH_IMAGE, {
          add_generation_prompt: true,
        });
        const inputs = await processor(text, image);
        const { logits } = await model(inputs);
        expect(logits.dims).toEqual([1, 80, 248320]);
        expect(logits.mean().item()).toBeCloseTo(0.000018217360775452107, 5);
      },
      MAX_TEST_EXECUTION_TIME,
    );

    it(
      "text-only (batch_size=1)",
      async () => {
        const text = processor.apply_chat_template(CONVERSATION, {
          add_generation_prompt: true,
        });
        const inputs = await processor(text);
        const generate_ids = await model.generate({
          ...inputs,
          max_new_tokens: 10,
          do_sample: false,
        });

        const new_tokens = generate_ids.slice(null, [inputs.input_ids.dims.at(-1), null]);
        expect(new_tokens.tolist()).toEqual([[122378n, 3582n, 191765n, 184900n, 126547n, 72561n, 42265n, 194621n, 184900n, 132161n]]);
      },
      MAX_TEST_EXECUTION_TIME,
    );

    it(
      "text + image (batch_size=1)",
      async () => {
        const text = processor.apply_chat_template(CONVERSATION_WITH_IMAGE, {
          add_generation_prompt: true,
        });
        const inputs = await processor(text, image);
        const generate_ids = await model.generate({
          ...inputs,
          max_new_tokens: 10,
          do_sample: false,
        });

        const new_tokens = generate_ids.slice(null, [inputs.input_ids.dims.at(-1), null]);
        expect(new_tokens.tolist()).toEqual([[151971n, 151971n, 83307n, 106852n, 196734n, 72561n, 42265n, 83307n, 151971n, 83307n]]);
      },
      MAX_TEST_EXECUTION_TIME,
    );

    // TODO: Enable when "Updating cos_cache and sin_cache in RotaryEmbedding" is supported on CPU Execution Provider.
    // Currently only works on WebGPU.
    it.skip(
      "generate w/ past_key_values",
      async () => {
        const conversation = [
          {
            role: "user",
            content: [{ type: "image" }, { type: "text", text: "What animal is this? Respond in one word." }],
          },
        ];

        const text = processor.apply_chat_template(conversation, {
          add_generation_prompt: true,
        });
        const inputs = await processor(text, image);

        const { sequences, past_key_values } = await model.generate({
          ...inputs,
          max_new_tokens: 8,
          return_dict_in_generate: true,
          do_sample: false,
        });

        const first_response = processor.batch_decode(sequences.slice(null, [inputs.input_ids.dims.at(-1), null]), { skip_special_tokens: true })[0];

        const continued_conversation = [
          ...conversation,
          {
            role: "assistant",
            content: [{ type: "text", text: first_response }],
          },
          {
            role: "user",
            content: [{ type: "text", text: "What color is this animal?" }],
          },
        ];

        const continued_text = processor.apply_chat_template(continued_conversation, {
          add_generation_prompt: true,
        });

        const no_pkv_inputs = await processor(continued_text, image);
        const no_pkv_outputs = await model.generate({
          ...no_pkv_inputs,
          max_new_tokens: 8,
          do_sample: false,
        });

        const pkv_inputs = await processor(continued_text);
        const pkv_outputs = await model.generate({
          ...pkv_inputs,
          image_grid_thw: inputs.image_grid_thw,
          past_key_values,
          max_new_tokens: 8,
          do_sample: false,
        });

        const no_pkv_new_tokens = no_pkv_outputs.slice(null, [no_pkv_inputs.input_ids.dims.at(-1), null]);
        const pkv_new_tokens = pkv_outputs.slice(null, [pkv_inputs.input_ids.dims.at(-1), null]);

        expect(no_pkv_new_tokens.dims).toEqual([1, 8]);
        expect(pkv_new_tokens.dims).toEqual([1, 8]);
      },
      MAX_TEST_EXECUTION_TIME,
    );

    afterAll(async () => {
      await model?.dispose();
    }, MAX_MODEL_DISPOSE_TIME);
  });

  describe("Qwen3_5ForCausalLM", () => {
    const model_id = "onnx-internal-testing/tiny-random-Qwen3_5ForConditionalGeneration";

    /** @type {Qwen3_5ForCausalLM} */
    let model;
    /** @type {AutoTokenizer} */
    let tokenizer;
    beforeAll(async () => {
      model = await Qwen3_5ForCausalLM.from_pretrained(model_id, DEFAULT_MODEL_OPTIONS);
      tokenizer = await AutoTokenizer.from_pretrained(model_id);
      tokenizer.padding_side = "left";
    }, MAX_MODEL_LOAD_TIME);

    it(
      "batch_size=1",
      async () => {
        const inputs = tokenizer("hello");
        const outputs = await model.generate({
          ...inputs,
          max_length: 10,
          do_sample: false,
        });
        expect(outputs.tolist()).toEqual([[14556n, 156450n, 73097n, 185118n, 163181n, 184900n, 194621n, 84592n, 162558n, 183046n]]);
      },
      MAX_TEST_EXECUTION_TIME,
    );

    it(
      "position_ids of cached steps",
      async () => {
        // Record the position_ids of every one-token (cached) decoder step.
        const session = model.sessions["decoder_model_merged"];
        const original_run = session.run;
        const steps = [];
        session.run = function (feeds, ...args) {
          const { position_ids } = feeds;
          if (position_ids.dims.at(-1) === 1) {
            steps.push(Array.from(position_ids.data, Number));
          }
          return original_run.call(this, feeds, ...args);
        };

        try {
          // Unpadded: the first generated token is at position `prompt_length`.
          const inputs = tokenizer("hello world, how are you?");
          const prompt_length = inputs.input_ids.dims[1];
          expect(prompt_length).toBeGreaterThan(1);
          await model.generate({ ...inputs, max_new_tokens: 4, do_sample: false });
          expect(steps).toEqual([0, 1, 2].map((step) => Array(3).fill(prompt_length + step)));

          // Left-padded batch: each row continues from its own last real position.
          steps.length = 0;
          const batch = tokenizer(["hello world", "hello world, how are you?"], { padding: true });
          const lengths = batch.attention_mask.tolist().map((row) => row.reduce((a, b) => a + Number(b), 0));
          expect(lengths[0]).toBeLessThan(lengths[1]);
          await model.generate({ ...batch, max_new_tokens: 4, do_sample: false });
          const expected = [0, 1, 2].map((step) => lengths.map((length) => length + step));
          // position_ids has shape [3, batch_size, 1]
          expect(steps).toEqual(expected.map((positions) => [...positions, ...positions, ...positions]));
        } finally {
          session.run = original_run;
        }
      },
      MAX_TEST_EXECUTION_TIME,
    );

    afterAll(async () => {
      await model?.dispose();
    }, MAX_MODEL_DISPOSE_TIME);
  });
};
