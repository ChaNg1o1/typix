import { base64ToDataURI, fetchUrlToDataURI } from "@/server/lib/util";
import openai from "openai";
import type { AiProvider, ApiProviderSettings, ApiProviderSettingsItem } from "../types/provider";
import { type ProviderSettingsType, chooseAblility, doParseSettings, findModel } from "../types/provider";

function createImageStreamFromDataUri(dataUri: string) {
	const [mimeTypePart, base64Data] = dataUri.split(",");
	if (!base64Data || !mimeTypePart) {
		throw new Error("Invalid DataURI format");
	}

	const mimeTypeMatch = mimeTypePart.match(/data:image\/([^;]+)/);
	const extension = mimeTypeMatch ? mimeTypeMatch[1] : "png";

	const binaryString = atob(base64Data);
	const bytes = new Uint8Array(binaryString.length);
	for (let i = 0; i < binaryString.length; i++) {
		bytes[i] = binaryString.charCodeAt(i);
	}

	const stream = {
		path: `image.${extension}`,
		async *[Symbol.asyncIterator]() {
			yield bytes;
		},
	};

	return stream;
}

const gptBestSettingsSchema = [
	{
		key: "apiKey",
		type: "password",
		required: true,
	},
	{
		key: "baseURL",
		type: "url",
		required: false,
		defaultValue: "https://api.gptbest.vip/v1",
	},
	{
		key: "model",
		type: "string",
		required: false,
		defaultValue: "gpt-image-2",
	},
] as const satisfies ApiProviderSettingsItem[];

export type GptBestSettings = ProviderSettingsType<typeof gptBestSettingsSchema>;

const aspectRatioSizes = {
	"1:1": "1024x1024",
	"16:9": "1792x1024",
	"9:16": "1024x1792",
	"4:3": "1536x1024",
	"3:4": "1024x1536",
};

const GptBest: AiProvider = {
	id: "gptbest",
	name: "GPTBest",
	supportCors: true,
	enabledByDefault: false,
	settings: gptBestSettingsSchema,
	models: [
		{
			id: "gpt-image-2",
			name: "GPT Image 2",
			ability: "i2i",
			maxInputImages: 3,
			enabledByDefault: true,
			supportedAspectRatios: ["1:1", "16:9", "9:16", "4:3", "3:4"],
		},
		{
			id: "gpt-image-1",
			name: "GPT Image 1",
			ability: "i2i",
			maxInputImages: 3,
			enabledByDefault: true,
			supportedAspectRatios: ["1:1", "16:9", "9:16", "4:3", "3:4"],
		},
	],
	parseSettings: <GptBestSettings>(settings: ApiProviderSettings) => {
		return doParseSettings(settings, gptBestSettingsSchema) as GptBestSettings;
	},
	generate: async (request, settings) => {
		const { baseURL, apiKey, model } = GptBest.parseSettings<GptBestSettings>(settings);

		const client = new openai.OpenAI({ baseURL, apiKey, dangerouslyAllowBrowser: true });

		let generateResult: openai.ImagesResponse;
		let size: any = null;
		if (request.aspectRatio) {
			size = aspectRatioSizes[request.aspectRatio];
		}
		try {
			switch (chooseAblility(request, findModel(GptBest, request.modelId).ability)) {
				case "t2i":
					generateResult = await client.images.generate({
						model,
						prompt: request.prompt,
						n: request.n || 1,
						size,
					});
					break;
				default:
					generateResult = await client.images.edit({
						model,
						image: createImageStreamFromDataUri(request.images![0]!),
						prompt: request.prompt,
						n: request.n || 1,
						size,
					});
					break;
			}
		} catch (e) {
			if (e instanceof openai.AuthenticationError || e instanceof openai.NotFoundError) {
				return {
					errorReason: "CONFIG_ERROR",
					images: [],
				};
			}
			throw e;
		}

		return {
			images: await Promise.all(
				(generateResult.data || []).map(async (image) => {
					if (image.b64_json) {
						return base64ToDataURI(image.b64_json);
					}
					if (image.url) {
						try {
							return await fetchUrlToDataURI(image.url);
						} catch (error) {
							console.error("GPTBest image fetch error:", error);
							return null;
						}
					}
					return undefined;
				}),
			).then((results) => results.filter(Boolean) as string[]),
		};
	},
};

export default GptBest;
